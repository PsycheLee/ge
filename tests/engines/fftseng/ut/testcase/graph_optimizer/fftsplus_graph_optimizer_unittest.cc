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
#include <iostream>
#include "ffts_llt_utils.h"
#define private public
#define protected public
#include "engine/engine_manager.h"
#include "common/sgt_slice_type.h"
#include "inc/ffts_configuration.h"
#include "inc/ffts_log.h"
#include "inc/ffts_error_codes.h"
#include "inc/ffts_type.h"
#include "graph/debug/ge_attr_define.h"
#include "optimizer/graph_optimizer/fftsplus_graph_optimizer.h"
#include "common/aicore_util_attr_define.h"
#include "common/configuration.h"
#include "common/aicore_util_constants.h"
#include "../test_utils.h"
#undef private
#undef protected

using namespace testing;
using namespace std;
using namespace ffts;
using namespace ge;
using FFTSPlusGraphOptimizerPtr = shared_ptr<FFTSPlusGraphOptimizer>;

tune::Status FFTSOptimizerStub1(ge::ComputeGraph &, std::string &, bool, uint32_t &) {
  return tune::FAILED;
}

tune::Status FFTSOptimizerStub2(ge::ComputeGraph &, std::string &, bool, uint32_t &) {
  return tune::SUCCESS;
}

class FftsPlusGraphOptimizerUTest : public testing::Test {
 protected:
  static void SetUpTestCase() {
    cout << "FftsPlusGraphOptimizerUTest SetUpTestCase" << endl;
  }
  static void TearDownTestCase() {
    cout << "FftsPlusGraphOptimizerUTest TearDownTestCase" << endl;
  }

  virtual void SetUp() {
    ffts_plus_graph_optimizer_ptr = make_shared<FFTSPlusGraphOptimizer>();
  }

  virtual void TearDown() {
    cout << "a test Tear Down" << endl;
  }

  NodePtr CreateNode() {
    FeTestOpDescBuilder builder;
    builder.SetName("test_tvm");
    builder.SetType("test_tvm");
    builder.AddInputDesc({288,32,16,16}, ge::FORMAT_NCHW, ge::DT_FLOAT);
    builder.AddOutputDesc({288,32,16,16}, ge::FORMAT_NCHW, ge::DT_FLOAT);
    NodePtr node =  builder.Finish();
    ge::AttrUtils::SetListInt(node->GetOpDesc(), ge::TVM_ATTR_NAME_THREAD_BLOCKDIM, {1, 1});
    ThreadSliceMap thread_slice_map;
    thread_slice_map.thread_mode = 0;
    ThreadSliceMapPtr thread_slice_map_ptr = std::make_shared<ThreadSliceMap>(thread_slice_map);
    std::string str_slice_info =
        "{\"dependencies\":[],\"thread_scopeId\":0,\"is_first_node_in_topo_order\":false,\"node_num_in_thread_scope\":0,\"is_input_node_of_thread_scope\":false,\"is_output_node_of_thread_scope\":false,\"threadMode\":0,\"slice_instance_num\":0,\"parallel_window_size\":0,\"thrad_id\":0,\"oriInputTensorShape\":[],\"oriOutputTensorShape\":[],\"original_node\":\"\",\"core_num\":[],\"cutType\":[],\"atomic_types\":[],\"thread_id\":0,\"same_atomic_clean_nodes\":[],\"input_axis\":[],\"output_axis\":[],\"input_tensor_indexes\":[],\"output_tensor_indexes\":[],\"input_tensor_slice\":[],\"output_tensor_slice\":[],\"ori_input_tensor_slice\":[],\"ori_output_tensor_slice\":[]}";
    (void)ge::AttrUtils::SetStr(node->GetOpDesc(), kAttrSgtJsonInfo, str_slice_info);
    (void)ge::AttrUtils::SetBool(node->GetOpDesc(), "_ffts_plus", true);
    (void)ge::AttrUtils::SetInt(node->GetOpDesc(), "_thread_mode", thread_slice_map.thread_mode);
    (void)node->GetOpDesc()->SetExtAttr(kAttrSgtStructInfo, thread_slice_map_ptr);
    return node;
  }

  void CreateGraph(ComputeGraphPtr& graph) {
    NodePtr tile = CreateNode();
    NodePtr tile_node = graph->AddNode(tile);
  }

  ge::NodePtr AddOneNode(ge::ComputeGraphPtr &graph,
                         string node_name, const string &node_type) {
    ge::OpDescPtr op = std::make_shared<ge::OpDesc>(node_name, node_type);
    ge::GeTensorDesc tensor_desc(ge::GeShape({10}), ge::FORMAT_NCHW, ge::DT_FLOAT);
    op->AddInputDesc(tensor_desc);
    op->AddOutputDesc(tensor_desc);
    return graph->AddNode(op);
  }

  NodePtr CreateNode1() {
    FeTestOpDescBuilder builder;
    builder.SetName("test_tvm");
    builder.SetType("test_tvm");
    builder.AddInputDesc({288,32,16,16}, ge::FORMAT_NCHW, ge::DT_FLOAT);
    builder.AddOutputDesc({288,32,16,16}, ge::FORMAT_NCHW, ge::DT_FLOAT);
    NodePtr node =  builder.Finish();
    ge::AttrUtils::SetListInt(node->GetOpDesc(), ge::TVM_ATTR_NAME_THREAD_BLOCKDIM, {1, 1});
    ThreadSliceMap thread_slice_map;
    thread_slice_map.thread_mode = 0;
    ThreadSliceMapPtr thread_slice_map_ptr = std::make_shared<ThreadSliceMap>(thread_slice_map);
    std::string str_slice_info;
    (void)ge::AttrUtils::SetStr(node->GetOpDesc(), kAttrSgtJsonInfo, str_slice_info);
    (void)ge::AttrUtils::SetBool(node->GetOpDesc(), "_ffts_plus", true);
    (void)ge::AttrUtils::SetInt(node->GetOpDesc(), "_thread_mode", thread_slice_map.thread_mode);
    return node;
  }

  void CreateGraph1(ComputeGraphPtr& graph) {
    NodePtr tile = CreateNode1();
    NodePtr tile_node = graph->AddNode(tile);
  }

  NodePtr CreateNode2() {
    FeTestOpDescBuilder builder;
    builder.SetName("test_tvm");
    builder.SetType("test_tvm");
    builder.AddInputDesc({288,32,16,16}, ge::FORMAT_NCHW, ge::DT_FLOAT);
    builder.AddOutputDesc({288,32,16,16}, ge::FORMAT_NCHW, ge::DT_FLOAT);
    NodePtr node =  builder.Finish();
    ge::AttrUtils::SetListInt(node->GetOpDesc(), ge::TVM_ATTR_NAME_THREAD_BLOCKDIM, {1, 1});
    ThreadSliceMap thread_slice_map;
    thread_slice_map.thread_mode = 1;
    ThreadSliceMapPtr thread_slice_map_ptr = std::make_shared<ThreadSliceMap>(thread_slice_map);
    std::string str_slice_info;
    (void)ge::AttrUtils::SetStr(node->GetOpDesc(), kAttrSgtJsonInfo, str_slice_info);
    (void)ge::AttrUtils::SetBool(node->GetOpDesc(), "_ffts_plus", true);
    (void)ge::AttrUtils::SetInt(node->GetOpDesc(), "_thread_mode", thread_slice_map.thread_mode);
    (void)node->GetOpDesc()->SetExtAttr(kAttrSgtStructInfo, thread_slice_map_ptr);
    return node;
  }

  void CreateGraph2(ComputeGraphPtr& graph) {
    NodePtr tile = CreateNode2();
    NodePtr tile_node = graph->AddNode(tile);
  }

  void CreateGraph3(ComputeGraphPtr& graph) {
    NodePtr tile = nullptr;
    NodePtr tile_node = graph->AddNode(tile);
  }

  void CreateGraph4(ComputeGraphPtr& graph) {
    auto node1 = AddOneNode(graph, "const1", "Constant");
    auto node2 = AddOneNode(graph, "identity", "Identity");
    ge::GraphUtils::AddEdge(node1->GetOutDataAnchor(0), node2->GetInDataAnchor(0));
  }

  static void CreateConv2dFixpipeGraph(ComputeGraphPtr graph) {
    OpDescPtr data = std::make_shared<OpDesc>("DATA0", "Data");
    OpDescPtr conv2d = std::make_shared<OpDesc>("conv2d", CONV2D);
    OpDescPtr fixpipe = std::make_shared<OpDesc>("fixpipe", "FixPipe");
    OpDescPtr out = std::make_shared<OpDesc>("out", "NetOutput");

    // add descriptor
    vector<int64_t> dims = {1, 2, 3, 3};
    GeShape shape(dims);

    GeTensorDesc in_desc2(shape);
    in_desc2.SetFormat(FORMAT_NHWC);
    in_desc2.SetOriginFormat(FORMAT_NHWC);
    in_desc2.SetDataType(DT_FLOAT16);
    data->AddOutputDesc("x", in_desc2);
    conv2d->AddInputDesc("x", in_desc2);
    conv2d->AddOutputDesc("y", in_desc2);
    fixpipe->AddInputDesc("x", in_desc2);
    fixpipe->AddOutputDesc("y", in_desc2);
    out->AddInputDesc("x", in_desc2);

    ge::AttrUtils::SetInt(conv2d, FE_IMPLY_TYPE, 6);
    ge::AttrUtils::SetInt(fixpipe, FE_IMPLY_TYPE, 6);
    NodePtr data_node = graph->AddNode(data);
    NodePtr conv2d_node = graph->AddNode(conv2d);
    NodePtr fixpipe_node = graph->AddNode(fixpipe);
    NodePtr out_node = graph->AddNode(out);
    (void)ge::AttrUtils::SetInt(data_node->GetOpDesc(), ge::ATTR_NAME_THREAD_SCOPE_ID, 0);
    (void)ge::AttrUtils::SetInt(conv2d_node->GetOpDesc(), ge::ATTR_NAME_THREAD_SCOPE_ID, 0);
    (void)ge::AttrUtils::SetInt(fixpipe_node->GetOpDesc(), ge::ATTR_NAME_THREAD_SCOPE_ID, 0);
    (void)ge::AttrUtils::SetInt(out_node->GetOpDesc(), ge::ATTR_NAME_THREAD_SCOPE_ID, 0);
    GraphUtils::AddEdge(data_node->GetOutDataAnchor(0), conv2d_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(conv2d_node->GetOutDataAnchor(0), fixpipe_node->GetInDataAnchor(0));
    GraphUtils::AddEdge(fixpipe_node->GetOutDataAnchor(0), out_node->GetInDataAnchor(0));
  }

 public:
  FFTSPlusGraphOptimizerPtr ffts_plus_graph_optimizer_ptr;
};

TEST_F(FftsPlusGraphOptimizerUTest, Initialize_FAILED) {
  map<string, string> options;
  string pre_soc_version = EngineManager::Instance(kFFTSPlusCoreName).GetSocVersion();
  EngineManager::Instance(kFFTSPlusCoreName).soc_version_ = "ascend910b2";

  std::string path = GetCodeDir() + "/tests/engines/fftseng/config/data/platform_config";
  std::string real_path = RealPath(path);
  fe::PlatformInfoManager::Instance().platform_info_map_.clear();
  fe::PlatformInfoManager::Instance().platform_infos_map_.clear();
  uint32_t init_ret = fe::PlatformInfoManager::Instance().LoadConfigFile(real_path);

  Status ret = ffts_plus_graph_optimizer_ptr->Initialize(options, nullptr);
  EXPECT_NE(ffts::FAILED, ret);
  EngineManager::Instance(kFFTSPlusCoreName).soc_version_ = pre_soc_version;
  fe::PlatformInfoManager::Instance().platform_infos_map_.clear();
}

TEST_F(FftsPlusGraphOptimizerUTest, Initialize_SUCCESS_1) {
  map<string, string> options;
  string pre_soc_version = EngineManager::Instance(kFFTSPlusCoreName).GetSocVersion();
  EngineManager::Instance(kFFTSPlusCoreName).soc_version_ = "ascend910b2";

  std::string path = GetCodeDir() + "/tests/engines/fftseng/config/data/platform_config";
  std::string real_path = RealPath(path);
  fe::PlatformInfoManager::Instance().platform_info_map_.clear();
  fe::PlatformInfoManager::Instance().platform_infos_map_.clear();
  uint32_t init_ret = fe::PlatformInfoManager::Instance().LoadConfigFile(real_path);

  std::map<std::string, std::vector<std::string>> a;
  std::map<std::string, std::vector<std::string>> b;
  a = b;
  fe::PlatFormInfos platform_infos;
  fe::OptionalInfos opti_compilation_infos;
  std::map<std::string, fe::PlatFormInfos> platform_infos_map;
  platform_infos.Init();
  std::map<std::string, std::string> res;
  res[kFFTSMode] = kFFTSPlus;
  platform_infos.SetPlatformRes(kSocInfo, res);
  platform_infos_map["ascend910b2"] = platform_infos;
  fe::PlatformInfoManager::Instance().platform_infos_map_ = platform_infos_map;

  ffts_plus_graph_optimizer_ptr->init_flag_ = true;
  Status ret = ffts_plus_graph_optimizer_ptr->Initialize(options, nullptr);
  EngineManager::Instance(kFFTSPlusCoreName).soc_version_ = pre_soc_version;
  fe::PlatformInfoManager::Instance().platform_infos_map_.clear();
  EXPECT_EQ(ffts::SUCCESS, ret);
}

TEST_F(FftsPlusGraphOptimizerUTest, Initialize_SUCCESS_2) {
  map<string, string> options;
  Status ret = ffts_plus_graph_optimizer_ptr->Initialize(options, nullptr);
  EXPECT_EQ(ffts::SUCCESS, ret);
}

TEST_F(FftsPlusGraphOptimizerUTest, Initialize_SUCCESS_3) {
  map<string, string> options;
  string pre_soc_version = EngineManager::Instance(kFFTSPlusCoreName).GetSocVersion();
  EngineManager::Instance(kFFTSPlusCoreName).soc_version_ = "ascend910b2";

  std::string path = GetCodeDir() + "/tests/engines/fftseng/config/data/platform_config";
  std::string real_path = RealPath(path);
  fe::PlatformInfoManager::Instance().platform_info_map_.clear();
  fe::PlatformInfoManager::Instance().platform_infos_map_.clear();
  uint32_t init_ret = fe::PlatformInfoManager::Instance().LoadConfigFile(real_path);

  std::map<std::string, std::vector<std::string>> a;
  std::map<std::string, std::vector<std::string>> b;
  a = b;
  fe::PlatFormInfos platform_infos;
  fe::OptionalInfos opti_compilation_infos;
  std::map<std::string, fe::PlatFormInfos> platform_infos_map;
  platform_infos.Init();
  std::map<std::string, std::string> res;
  res[kFFTSMode] = kFFTSPlus;
  platform_infos.SetPlatformRes(kSocInfo, res);
  platform_infos_map["ascend910b2"] = platform_infos;
  fe::PlatformInfoManager::Instance().platform_infos_map_ = platform_infos_map;

  Status ret = ffts_plus_graph_optimizer_ptr->Initialize(options, nullptr);
  EngineManager::Instance(kFFTSPlusCoreName).soc_version_ = pre_soc_version;
  fe::PlatformInfoManager::Instance().platform_infos_map_.clear();
  EXPECT_EQ(ffts::FAILED, ret);
}

TEST_F(FftsPlusGraphOptimizerUTest, Finalize_SUCCESS_1) {
  Status ret = ffts_plus_graph_optimizer_ptr->Finalize();
  EXPECT_EQ(ffts::SUCCESS, ret);
}

TEST_F(FftsPlusGraphOptimizerUTest, Finalize_SUCCESS_2) {
  ffts_plus_graph_optimizer_ptr->lx_fusion_plugin_ffts_plus_ = std::make_shared<PluginManager>("plugin_path");
  ffts_plus_graph_optimizer_ptr->init_flag_ = true;
  Status ret = ffts_plus_graph_optimizer_ptr->Finalize();
  EXPECT_EQ(ffts::SUCCESS, ret);
}

TEST_F(FftsPlusGraphOptimizerUTest, OptimizeOriginalGraph_FAILED) {
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("_sgt_sub_graph");
  CreateGraph(graph);
  Status ret = ffts_plus_graph_optimizer_ptr->OptimizeOriginalGraph(*graph);
  EXPECT_EQ(ffts::FAILED, ret);
}

TEST_F(FftsPlusGraphOptimizerUTest, OptimizeOriginalGraph_SUCCESS) {
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("_sgt_sub_graph");
  CreateGraph(graph);
  ffts_plus_graph_optimizer_ptr->init_flag_ = true;
  Status ret = ffts_plus_graph_optimizer_ptr->OptimizeOriginalGraph(*graph);
  EXPECT_EQ(ffts::SUCCESS, ret);
}

TEST_F(FftsPlusGraphOptimizerUTest, OptimizeFusedGraph_FAILED_1) {
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("_sgt_sub_graph");
  CreateGraph(graph);
  ffts_plus_graph_optimizer_ptr->init_flag_ = false;
  Status ret = ffts_plus_graph_optimizer_ptr->OptimizeFusedGraph(*graph);
  EXPECT_EQ(ffts::FAILED, ret);
}

TEST_F(FftsPlusGraphOptimizerUTest, OptimizeFusedGraph_FAILED_2) {
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("_sgt_sub_graph");
  CreateGraph(graph);
  ffts_plus_graph_optimizer_ptr->init_flag_ = true;
  ffts_plus_graph_optimizer_ptr->FFTSOptimizer_ = FFTSOptimizerStub1;
  ffts::Configuration::Instance().runmode_ = "ffts";
  Status ret = ffts_plus_graph_optimizer_ptr->OptimizeFusedGraph(*graph);
  EXPECT_EQ(ffts::FAILED, ret);
  ffts::Configuration::Instance().runmode_ = "";
}

TEST_F(FftsPlusGraphOptimizerUTest, OptimizeFusedGraph_with_virtual_type_not_enable) {
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("_sgt_sub_graph");
  CreateGraph(graph);
  ffts_plus_graph_optimizer_ptr->init_flag_ = true;
  fe::Configuration::Instance(fe::AI_CORE_NAME).config_param_vec_[static_cast<size_t>(fe::CONFIG_PARAM::VirtualType)] = 1;
  Status ret = ffts_plus_graph_optimizer_ptr->OptimizeFusedGraph(*graph);
  EXPECT_EQ(ffts::SUCCESS, ret);
}

TEST_F(FftsPlusGraphOptimizerUTest, OptimizeFusedGraph_SUCCESS) {
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("_sgt_sub_graph");
  CreateGraph(graph);
  graph->SetExtAttr(fe::kPartSrcGraph, graph);
  ffts_plus_graph_optimizer_ptr->GetSliceInfo(*graph);
  ffts_plus_graph_optimizer_ptr->init_flag_ = true;
  ffts_plus_graph_optimizer_ptr->FFTSOptimizer_ = FFTSOptimizerStub2;
  Status ret = ffts_plus_graph_optimizer_ptr->OptimizeFusedGraph(*graph);
  EXPECT_EQ(ffts::SUCCESS, ret);
}

TEST_F(FftsPlusGraphOptimizerUTest, GetAttributes_SUCCESS) {
  ge::GraphOptimizerAttribute attrs;
  Status ret = ffts_plus_graph_optimizer_ptr->GetAttributes(attrs);
  EXPECT_EQ(ffts::SUCCESS, ret);
}

TEST_F(FftsPlusGraphOptimizerUTest, OptimizeWholeGraph_SUCCESS) {
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("_sgt_sub_graph");
  Status ret = ffts_plus_graph_optimizer_ptr->OptimizeWholeGraph(*graph);
  EXPECT_EQ(ffts::SUCCESS, ret);
}

TEST_F(FftsPlusGraphOptimizerUTest, CreateFunctionOp_SUCCESS) {
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("_sgt_sub_graph");
  vector<ge::NodePtr> node_vec;
  ge::OpDescPtr op_desc_ptr = ffts_plus_graph_optimizer_ptr->CreateFunctionOp(node_vec);
  bool flag = false;
  if (op_desc_ptr == nullptr) {
    flag = true;
  }
  EXPECT_EQ(true, flag);
}

TEST_F(FftsPlusGraphOptimizerUTest, CreateFunctionOpSubGraph_FAILED) {
  ge::NodePtr function_node;
  std::vector<ge::NodePtr> node_vec;
  EdgeLists el;
  std::shared_ptr<fe::GraphComm> graph_comm_ptr;
  Status ret = ffts_plus_graph_optimizer_ptr->CreateFunctionOpSubGraph(function_node, node_vec, el,
                                                                       graph_comm_ptr);
  EXPECT_EQ(ffts::FAILED, ret);
}


TEST_F(FftsPlusGraphOptimizerUTest, UpdateDyNodeAxis_success) {
  NodePtr node = CreateNode();
  ge::GeTensorDescPtr in_tensor_ptr = node->GetOpDesc()->MutableInputDesc(0);
  std::pair<int64_t, int64_t> tmp = {3, 10};
  std::vector<std::pair<int64_t, int64_t>> shape_range;
  shape_range.emplace_back(tmp);
  in_tensor_ptr->SetShapeRange(shape_range);
  in_tensor_ptr->SetOriginShapeRange(shape_range);
  ge::GeTensorDescPtr out_tensor_ptr = node->GetOpDesc()->MutableOutputDesc(0);
  out_tensor_ptr->SetShapeRange(shape_range);
  out_tensor_ptr->SetOriginShapeRange(shape_range);
  ffts::ThreadSliceMapPtr slice_info_ptr = make_shared<ThreadSliceMap>();
  slice_info_ptr->thread_mode = kAutoMode;
  slice_info_ptr->input_tensor_indexes.emplace_back(0);
  slice_info_ptr->input_axis.emplace_back(0);
  slice_info_ptr->output_tensor_indexes.emplace_back(0);
  slice_info_ptr->output_axis.emplace_back(0);
  (void)node->GetOpDesc()->SetExtAttr(kAttrSgtStructInfo, slice_info_ptr);
  ffts_plus_graph_optimizer_ptr->sta_in_dy_flag_ = false;
  Status ret = ffts_plus_graph_optimizer_ptr->UpdateDyNodeAxis(node);
  EXPECT_EQ(ffts::SUCCESS, ret);
  slice_info_ptr->input_tensor_slice.emplace_back(0);
  ret = ffts_plus_graph_optimizer_ptr->UpdateDyNodeAxis(node);
  std::vector<std::pair<int64_t, int64_t>> shape_ranges;
  (void)in_tensor_ptr->GetShapeRange(shape_ranges);
  EXPECT_EQ(shape_ranges[0].first, 1);
  EXPECT_EQ(in_tensor_ptr->MutableShape().GetDim(0), -1);
  EXPECT_EQ(ffts::SUCCESS, ret);
}
TEST_F(FftsPlusGraphOptimizerUTest, UpdateDyNodeAxis_fail) {
  NodePtr node = CreateNode();
  ge::GeTensorDescPtr in_tensor_ptr = node->GetOpDesc()->MutableInputDesc(0);
  std::pair<int64_t, int64_t> tmp = {3, 10};
  std::vector<std::pair<int64_t, int64_t>> shape_range;
  shape_range.emplace_back(tmp);
  in_tensor_ptr->SetShapeRange(shape_range);
  ge::GeTensorDescPtr out_tensor_ptr = node->GetOpDesc()->MutableOutputDesc(0);
  ffts::ThreadSliceMapPtr slice_info_ptr = make_shared<ThreadSliceMap>();
  slice_info_ptr->thread_mode = kAutoMode;
  slice_info_ptr->input_tensor_indexes.emplace_back(0);
  slice_info_ptr->input_axis.emplace_back(0);
  slice_info_ptr->output_tensor_indexes.emplace_back(0);
  slice_info_ptr->output_axis.emplace_back(0);
  (void)node->GetOpDesc()->SetExtAttr(kAttrSgtStructInfo, slice_info_ptr);
  ffts_plus_graph_optimizer_ptr->sta_in_dy_flag_ = false;
  Status ret = ffts_plus_graph_optimizer_ptr->UpdateDyNodeAxis(node);
  EXPECT_EQ(ffts::SUCCESS, ret);
  in_tensor_ptr->SetOriginShapeRange(shape_range);
  ret = ffts_plus_graph_optimizer_ptr->UpdateDyNodeAxis(node);
  EXPECT_EQ(ffts::SUCCESS, ret);
  out_tensor_ptr->SetShapeRange(shape_range);
  ret = ffts_plus_graph_optimizer_ptr->UpdateDyNodeAxis(node);
  EXPECT_EQ(ffts::SUCCESS, ret);
}
TEST_F(FftsPlusGraphOptimizerUTest, OptimizeGraphBeforeBuild_FAILED) {
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("_sgt_sub_graph");
  CreateGraph(graph);
  Status ret = ffts_plus_graph_optimizer_ptr->OptimizeGraphBeforeBuild(*graph);
  EXPECT_EQ(ffts::SUCCESS, ret);
}

TEST_F(FftsPlusGraphOptimizerUTest, TransSubGraphToFunctionOp_FAILED) {
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("_sgt_sub_graph");
  CreateGraph(graph);
  for(auto node : graph->GetDirectNode()) {
    (void)ge::AttrUtils::SetInt(node->GetOpDesc(), ge::ATTR_NAME_THREAD_SCOPE_ID, 1);
  }
  Status ret = ffts_plus_graph_optimizer_ptr->TransSubGraphToFunctionOp(*graph);
  EXPECT_EQ(ffts::FAILED, ret);
}


TEST_F(FftsPlusGraphOptimizerUTest, MakeupSingleopsToFunctionOp_SUCCESS_node_3) {
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("_traditional_graph");

  auto node1 = AddOneNode(graph, "conv1", "Conv2D");
  auto node2 = AddOneNode(graph, "Relu2", "Relu");
  auto node3 = AddOneNode(graph, "LeakyRelu3", "LeakyRelu");
  ge::GraphUtils::AddEdge(node1->GetOutDataAnchor(0), node2->GetInDataAnchor(0));
  ge::GraphUtils::AddEdge(node2->GetOutDataAnchor(0), node3->GetInDataAnchor(0));

  graph->SetExtAttr("part_src_graph", graph);
  Status ret = ffts_plus_graph_optimizer_ptr->MakeupSingleopsToFunctionOp(*graph);
  EXPECT_EQ(ffts::SUCCESS, ret);
  int node_num = 0;
  for(auto &node : graph->GetDirectNode()) {
    node_num++;
  }
  EXPECT_EQ(node_num, 3);
}

TEST_F(FftsPlusGraphOptimizerUTest, MakeupSingleopsToFunctionOp_SUCCESS_node_5) {
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("_traditional_graph");
  ge::OpDescPtr op0 = std::make_shared<ge::OpDesc>("placehorlder", "PlaceHolder");
  ge::GeTensorDesc tensor_desc(ge::GeShape({10}), ge::FORMAT_NCHW, ge::DT_FLOAT);
  op0->AddOutputDesc(tensor_desc);
  auto node0 = graph->AddNode(op0);
  auto node1 = AddOneNode(graph, "conv1", "Conv2D");
  auto node2 = AddOneNode(graph, "Relu2", "Relu");
  auto node3 = AddOneNode(graph, "LeakyRelu3", "LeakyRelu");
  auto node4 = AddOneNode(graph, "relu4", "Relu");
  auto node5 = AddOneNode(graph, "LeakyRelu5", "Relu");
  ge::OpDescPtr op6 = std::make_shared<ge::OpDesc>("end", "End");
  op6->AddInputDesc(tensor_desc);
  auto node6 = graph->AddNode(op6);

  ge::GraphUtils::AddEdge(node0->GetOutDataAnchor(0), node1->GetInDataAnchor(0));
  ge::GraphUtils::AddEdge(node1->GetOutDataAnchor(0), node2->GetInDataAnchor(0));
  ge::GraphUtils::AddEdge(node2->GetOutDataAnchor(0), node3->GetInDataAnchor(0));
  ge::GraphUtils::AddEdge(node3->GetOutDataAnchor(0), node4->GetInDataAnchor(0));
  ge::GraphUtils::AddEdge(node4->GetOutDataAnchor(0), node5->GetInDataAnchor(0));
  ge::GraphUtils::AddEdge(node5->GetOutDataAnchor(0), node6->GetInDataAnchor(0));

  graph->SetExtAttr("part_src_graph", graph);
  string session_graph_id = "-1_8";
  AttrUtils::SetStr(graph, ATTR_NAME_SESSION_GRAPH_ID, session_graph_id);
  Status ret = ffts_plus_graph_optimizer_ptr->MakeupSingleopsToFunctionOp(*graph);
  EXPECT_EQ(ffts::SUCCESS, ret);
  int node_num = 0;
  for(auto &node : graph->GetDirectNode()) {
    node_num++;
  }
  EXPECT_EQ(node_num, 3);
}

TEST_F(FftsPlusGraphOptimizerUTest, MakeupSingleopsToFunctionOp_empty_const) {
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("_traditional_graph");
  ge::OpDescPtr op0 = std::make_shared<ge::OpDesc>("placehorlder", "PlaceHolder");
  ge::GeTensorDesc tensor_desc(ge::GeShape({10}), ge::FORMAT_NCHW, ge::DT_FLOAT);
  op0->AddOutputDesc(tensor_desc);
  auto node0 = graph->AddNode(op0);
  auto node1 = AddOneNode(graph, "conv1", "Conv2D");
  auto node2 = AddOneNode(graph, "Relu2", "Relu");
  auto node3 = AddOneNode(graph, "LeakyRelu3", "LeakyRelu");
  auto node4 = AddOneNode(graph, "relu4", "Relu");
  auto ge_tensor = std::make_shared<GeTensor>();
  uint8_t data_buf[4096] = {0};
  data_buf[0] = 23;
  data_buf[10] = 32;
  ge_tensor->SetData(data_buf, 4096);
  auto empty_node = AddOneNode(graph, "const0", "Const");
  (void)ge::AttrUtils::SetTensor(empty_node->GetOpDesc(), ge::ATTR_NAME_WEIGHTS, ge_tensor);
  empty_node->GetOpDesc()->MutableOutputDesc(0)->SetShape(ge::GeShape({0}));
  auto node5 = AddOneNode(graph, "LeakyRelu5", "Relu");
  ge::OpDescPtr op6 = std::make_shared<ge::OpDesc>("end", "End");
  op6->AddInputDesc(tensor_desc);
  auto node6 = graph->AddNode(op6);

  ge::GraphUtils::AddEdge(node0->GetOutDataAnchor(0), node1->GetInDataAnchor(0));
  ge::GraphUtils::AddEdge(node1->GetOutDataAnchor(0), node2->GetInDataAnchor(0));
  ge::GraphUtils::AddEdge(node2->GetOutDataAnchor(0), node3->GetInDataAnchor(0));
  ge::GraphUtils::AddEdge(node3->GetOutDataAnchor(0), node4->GetInDataAnchor(0));
  ge::GraphUtils::AddEdge(node4->GetOutDataAnchor(0), empty_node->GetInDataAnchor(0));
  ge::GraphUtils::AddEdge(empty_node->GetOutDataAnchor(0), node5->GetInDataAnchor(0));
  ge::GraphUtils::AddEdge(node5->GetOutDataAnchor(0), node6->GetInDataAnchor(0));

  graph->SetExtAttr("part_src_graph", graph);
  string session_graph_id = "-1_8";
  AttrUtils::SetStr(graph, ATTR_NAME_SESSION_GRAPH_ID, session_graph_id);
  Status ret = ffts_plus_graph_optimizer_ptr->MakeupSingleopsToFunctionOp(*graph);
  EXPECT_EQ(ffts::SUCCESS, ret);
  int node_num = 0;
  for(auto &node : graph->GetDirectNode()) {
  node_num++;
  }
  EXPECT_EQ(node_num, 8);
}

TEST_F(FftsPlusGraphOptimizerUTest, MakeupSingleopsToFunctionOp_SUCCESS_one_node_two_input) {
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("_traditional_graph");
  ge::OpDescPtr op0 = std::make_shared<ge::OpDesc>("placehorlder", "PlaceHolderFake");
  ge::GeTensorDesc tensor_desc(ge::GeShape({10}), ge::FORMAT_NCHW, ge::DT_FLOAT);
  op0->AddOutputDesc(tensor_desc);
  auto node0 = graph->AddNode(op0);
  ge::OpDescPtr opA = std::make_shared<ge::OpDesc>("A", "A");
  opA->AddInputDesc(tensor_desc);
  opA->AddOutputDesc(tensor_desc);
  opA->AddOutputDesc(tensor_desc);
  auto node1 = graph->AddNode(opA);
  auto node3 = AddOneNode(graph, "C", "C");
  ge::OpDescPtr opD = std::make_shared<ge::OpDesc>("D", "D");
  opD->AddInputDesc(tensor_desc);
  opD->AddInputDesc(tensor_desc);
  opD->AddOutputDesc(tensor_desc);
  auto nodeD = graph->AddNode(opD);
  ge::OpDescPtr op4 = std::make_shared<ge::OpDesc>("end", "End");
  op4->AddInputDesc(tensor_desc);
  auto node4 = graph->AddNode(op4);

  ge::GraphUtils::AddEdge(node0->GetOutDataAnchor(0), node1->GetInDataAnchor(0));
  ge::GraphUtils::AddEdge(node1->GetOutDataAnchor(0), nodeD->GetInDataAnchor(0));
  ge::GraphUtils::AddEdge(node1->GetOutDataAnchor(1), node3->GetInDataAnchor(0));
  ge::GraphUtils::AddEdge(nodeD->GetOutDataAnchor(0), node4->GetInDataAnchor(1));
  ge::GraphUtils::AddEdge(node3->GetOutDataAnchor(0), nodeD->GetInDataAnchor(1));

  ge::AttrUtils::SetInt(node3->GetOpDesc(), ge::ATTR_NAME_UNKNOWN_SHAPE_TYPE, ge::DEPEND_SHAPE_RANGE);
  ge::AttrUtils::SetInt(node0->GetOpDesc(), ge::ATTR_NAME_UNKNOWN_SHAPE_TYPE, ge::DEPEND_SHAPE_RANGE);

  graph->SetExtAttr("part_src_graph", graph);
  string session_graph_id = "-1_8";
  AttrUtils::SetStr(graph, ATTR_NAME_SESSION_GRAPH_ID, session_graph_id);
  Status ret = ffts_plus_graph_optimizer_ptr->MakeupSingleopsToFunctionOp(*graph);
  EXPECT_EQ(ffts::SUCCESS, ret);
  int node_num = 0;
  for(auto &node : graph->GetDirectNode()) {
    node_num++;
  }
  EXPECT_EQ(node_num, 5);
}


namespace ffts{
  extern Status CheckIfUnknownSubGraph(ge::ComputeGraph& graph, bool &unknown_flag);
  extern bool IsFullStaticInDynamicGraph(bool unknown_flag, const std::vector<ge::NodePtr> &node_vec);
}
TEST_F(FftsPlusGraphOptimizerUTest, CheckIfUnknownSubGraph_test1) {
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("_sgt_sub_graph");
  CreateGraph(graph);
  for(auto node : graph->GetDirectNode()) {
    (void)ge::AttrUtils::SetInt(node->GetOpDesc(), ge::ATTR_NAME_THREAD_SCOPE_ID, 1);
  }
  OpDescPtr part_op = std::make_shared<OpDesc>("partition_node", "partition_node");
  ComputeGraphPtr parent_graph = std::make_shared<ComputeGraph>("_sgt_p_graph");
  CreateGraph(parent_graph);
  NodePtr pare_node = parent_graph->AddNode(part_op);
  graph->SetParentNode(pare_node);
  bool unknown_flag = false;
  auto ret = CheckIfUnknownSubGraph(*graph, unknown_flag);
  EXPECT_NE(ffts::SUCCESS, ret);

  graph->SetExtAttr(fe::kPartSrcGraph, parent_graph);
  ret = CheckIfUnknownSubGraph(*graph, unknown_flag);
  EXPECT_EQ(ffts::SUCCESS, ret);
  EXPECT_EQ(unknown_flag, false);

  for (auto node : parent_graph->GetDirectNode()) {
  auto tensor_desc = node->GetOpDesc()->MutableInputDesc(0);
    if (tensor_desc != nullptr) {
      tensor_desc->SetShape(GeShape({-2}));
    }
  }
  ret = CheckIfUnknownSubGraph(*graph, unknown_flag);
  EXPECT_EQ(ffts::SUCCESS, ret);
  EXPECT_EQ(unknown_flag, true);

  auto test_node = graph->FindNode("test_tvm");
  EXPECT_NE(test_node, nullptr);
  std::vector<ge::NodePtr> node_vec = {test_node};
  ret = IsFullStaticInDynamicGraph(false, node_vec);
  EXPECT_EQ(ret, false);

  ret = IsFullStaticInDynamicGraph(true, node_vec);
  EXPECT_EQ(ret, true);

  auto tensor_desc = test_node->GetOpDesc()->MutableInputDesc(0);
  std::vector<int64_t> shape = {1, -1, -1, 224};
  tensor_desc->SetShape(GeShape(shape));
  test_node->GetOpDesc()->DelAttr("_unknown_shape");
  ret = IsFullStaticInDynamicGraph(true, node_vec);
  EXPECT_EQ(ret, false);
}

TEST_F(FftsPlusGraphOptimizerUTest, InitLibPath_SUCCESS) {
  Status ret = ffts_plus_graph_optimizer_ptr->InitLibPath();
  EXPECT_EQ(ffts::SUCCESS, ret);
}

TEST_F(FftsPlusGraphOptimizerUTest, fixpipe_function_op_sub_graph)
{
  auto graph = std::make_shared<ComputeGraph>("test");
  ge::OpDescPtr opdesc = std::make_shared<ge::OpDesc>("node1", "PartitionCalled");
  ge::NodePtr node = graph->AddNode(opdesc);
  auto sub_graph = std::make_shared<ComputeGraph>("sub_graph");
  CreateConv2dFixpipeGraph(sub_graph);
  sub_graph->SetParentGraph(graph);
  sub_graph->SetParentNode(node);
  graph->AddSubgraph(sub_graph->GetName(), sub_graph);

  graph->SetExtAttr("part_src_graph", graph);
  Status status = ffts_plus_graph_optimizer_ptr->ConvertPartitionCalledOp(*(graph.get()));
  EXPECT_EQ(ffts::FAILED, status);
}

TEST_F(FftsPlusGraphOptimizerUTest, OptimizeGraphBeforeBuild_WINDOWSIZE) {
  auto graph = std::make_shared<ComputeGraph>("test");
  ge::OpDescPtr opdesc = std::make_shared<ge::OpDesc>("node1", "PartitionCalled");
  ge::NodePtr node = graph->AddNode(opdesc);
  auto sub_graph = std::make_shared<ComputeGraph>("_sgt_sub_graph");
  CreateGraph(sub_graph);
  sub_graph->SetParentGraph(graph);
  sub_graph->SetParentNode(node);
  graph->AddSubgraph(sub_graph->GetName(), sub_graph);
  graph->SetExtAttr("part_src_graph", graph);
  Status status = ffts_plus_graph_optimizer_ptr->OptimizeGraphBeforeBuild(*graph);
  EXPECT_EQ(ffts::SUCCESS, status);
}

TEST_F(FftsPlusGraphOptimizerUTest, JudgeSubGraphFftsMode_WINDOWSIZE_FAILE_1) {
  auto sub_graph = std::make_shared<ComputeGraph>("_sgt_sub_graph");
  CreateGraph1(sub_graph);
  Status status = ffts_plus_graph_optimizer_ptr->JudgeSubGraphFftsMode(*sub_graph);
  EXPECT_EQ(ffts::SUCCESS, status);
}

TEST_F(FftsPlusGraphOptimizerUTest, JudgeSubGraphFftsMode_WINDOWSIZE_FAILE_2) {
   auto sub_graph = std::make_shared<ComputeGraph>("_sgt_sub_graph");
  CreateGraph2(sub_graph);
  Status status = ffts_plus_graph_optimizer_ptr->JudgeSubGraphFftsMode(*sub_graph);
  EXPECT_EQ(ffts::SUCCESS, status);
}

TEST_F(FftsPlusGraphOptimizerUTest, JudgeSubGraphFftsMode_WINDOWSIZE_FAILE_3) {
  auto sub_graph = std::make_shared<ComputeGraph>("_sgt_sub_graph");
  CreateGraph3(sub_graph);
  Status status = ffts_plus_graph_optimizer_ptr->JudgeSubGraphFftsMode(*sub_graph);
  EXPECT_EQ(ffts::SUCCESS, status);
}

TEST_F(FftsPlusGraphOptimizerUTest, OptimizeFusedGraph_CONVERAGE) {
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("_sgt_sub_graph");
  CreateGraph4(graph);
  ffts_plus_graph_optimizer_ptr->GetSliceInfo(*graph);
  ffts_plus_graph_optimizer_ptr->init_flag_ = true;
  ffts_plus_graph_optimizer_ptr->FFTSOptimizer_ = FFTSOptimizerStub2;
  Status ret = ffts_plus_graph_optimizer_ptr->OptimizeFusedGraph(*graph);
  EXPECT_EQ(ffts::SUCCESS, ret);
}
