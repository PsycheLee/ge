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
#include <list>
#include "ffts_llt_utils.h"
#define private public
#define protected public
#include "common/sgt_slice_type.h"
#include "engine/engine_manager.h"
#include "inc/ffts_type.h"
#include "inc/ffts_log.h"
#include "inc/ffts_error_codes.h"
#include "task_builder/fftsplus_ops_kernel_builder.h"
#include "task_builder/data_ctx/cache_persistent_manual_task_builder.h"
#include "graph/node.h"
#include "graph_builder_utils.h"
#include "graph/utils/tensor_utils.h"
#include "graph/compute_graph.h"
#include "graph/op_kernel_bin.h"
#include "runtime/context.h"
#include "runtime/stream.h"
#include "runtime/rt_model.h"
#include "runtime/kernel.h"
#include "ops_store/ops_kernel_manager.h"
#include "optimizer/graph_optimizer/fftsplus_graph_optimizer.h"
#include "optimizer/cache_optimizer/cache_manager.h"
#include "../../../graph_constructor/graph_constructor.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/utils/op_desc_utils_ex.h"
#include "../test_utils.h"

using namespace std;
using namespace ffts;
using namespace ge;
using namespace fe;
using FFTSPlusGraphOptimizerPtr = std::shared_ptr<FFTSPlusGraphOptimizer>;
class UTEST_CACHE_PERSISTETNT : public testing::Test {
 protected:

  void SetUp() {

  }

  void TearDown() {


  }
};

void SecondGraphPartition(ComputeGraphPtr &sub_graph, ge::NodePtr &place_holder0, ge::NodePtr &place_holder1,
                          const ge::GeShape &shape, bool set_thread_scope=true) {
  auto op_desc_plhd0 = place_holder0->GetOpDesc();
  auto op_desc_plhd1 = place_holder1->GetOpDesc();
  ge::OpDescUtilsEx::SetType(op_desc_plhd0, "Const");
  op_desc_plhd0->SetName("const_pld0");
  if (set_thread_scope) {
    (void)ge::AttrUtils::SetListInt(op_desc_plhd0, kCachePersistScopeIds, {13});
  }

  ge::OpDescUtilsEx::SetType(op_desc_plhd1, "Const");
  op_desc_plhd1->SetName("const_pld1");
}

void CreateOptionalInputGraph() {
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>("default");
  const std::string CONV2D = "Conv2D";
  const std::string CONCATD = "ConcatD";
  const std::string CONCAT_DIM = "concat_dim";
  OpDescPtr conv1 = std::make_shared<OpDesc>("conv1", CONV2D);
  OpDescPtr conv2 = std::make_shared<OpDesc>("conv2", CONV2D);
  OpDescPtr concat = std::make_shared<OpDesc>("concat", CONCATD);
  (void) ge::AttrUtils::SetInt(concat, CONCAT_DIM, 1);

  // add descriptor
  ge::GeShape shape1({1, -1, 14, 14});
  ge::GeShape shape2({1, -1, 14, 14});
  GeTensorDesc out_desc1(shape1, ge::FORMAT_NC1HWC0, ge::DT_FLOAT);
  out_desc1.SetOriginFormat(ge::FORMAT_NCHW);
  out_desc1.SetOriginDataType(ge::DT_FLOAT);
  out_desc1.SetOriginShape(shape1);
  GeTensorDesc out_desc2(shape2, ge::FORMAT_NC1HWC0, ge::DT_FLOAT);
  out_desc2.SetOriginFormat(ge::FORMAT_NCHW);
  out_desc2.SetOriginDataType(ge::DT_FLOAT);
  out_desc2.SetOriginShape(shape2);
  conv1->AddOutputDesc(out_desc1);
  conv2->AddOutputDesc(out_desc2);
  concat->AddInputDesc(out_desc1);
  concat->AddInputDesc(out_desc2);
  std::vector<int64_t> shape_vec;
  ge::GeShape null_shape(shape_vec);
  GeTensorDesc out_desc_null(null_shape, ge::FORMAT_RESERVED, ge::DT_UNDEFINED);
  conv2->AddInputDesc(out_desc_null);

  // create nodes
  NodePtr conv1_node = graph->AddNode(conv1);
  NodePtr conv2_node = graph->AddNode(conv2);
  NodePtr concat_node = graph->AddNode(concat);
  NodePtr func_node = graph->AddNode(concat);
  /*
  *  Conv2d     Conv2d
  *      \       /
  *        Concat(concat_dim=0)
  *          |
  */
  ge::GraphUtils::AddEdge(conv1_node->GetOutDataAnchor(0),
                          concat_node->GetInDataAnchor(0));
  ge::GraphUtils::AddEdge(conv2_node->GetOutDataAnchor(0),
                          concat_node->GetInDataAnchor(1));
  vector<NodePtr> nodes = {conv2_node};
  FFTSPlusGraphOptimizer ffts_plus;
  std::shared_ptr<fe::GraphComm> graph_comm_ptr = nullptr;
  FFTS_MAKE_SHARED(graph_comm_ptr = std::make_shared<fe::GraphComm>(kFFTSPlusCoreName), return);
  FFTS_CHECK(graph_comm_ptr == nullptr, FFTS_LOGE("graphCommPtr is nullptr."), return);
  ffts_plus.graph_comm_ptr_ = graph_comm_ptr;
  EdgeLists el;
  ge::AnchorPtr in_anchor(conv2_node, 0);
  ge::AnchorPtr out_anchor;
  fe::FusionDataFlow data_flow;
  data_flow.edge = std::make_pair(out_anchor, in_anchor);
  el.input_edge_list.emplace_back(data_flow);
  ComputeGraphPtr src_graph = std::make_shared<ComputeGraph>("src_graph");
  graph->SetExtAttr("part_src_graph", src_graph);
  ffts_plus.CreateFunctionOpSubGraph(func_node, nodes, el, ffts_plus.graph_comm_ptr_);
}

Status CreateGraphOfFunctionOp1(ComputeGraphPtr graph, ge::NodePtr &const_node,
                                ge::NodePtr &place_holder0, ge::NodePtr &place_holder1,
                                const ge::GeShape &shape,
                                bool set_thread_scope=true) {
  /* In this graph we will create a function op case
   * which have three inputs and three outputs.
   * Graph will be like:
   * parent node of placeholder:
   *                   (Const                    Constant)
   *                     |                          |
   *                PlaceHolder0               PlaceHolder1
   *                     |      \                   |
   *                     |       \                  |
   *                     |        \                 |
   *                     |         \                |
   *                  am1(5HD)     am2(NCHW)      am3(Fz)
   *                     |           |              |
   *                     |           |              |
   *                  x1(5HD)     x2(NCHW)      x3(Fz)
   *                     |           |              |
   *                     |           |              |
   *                 Conv2D(5HD)  am4(NCHW)  Conv2D(Fz)
   *                     \           |         /
   *                       \         |        /
   *                         \       |       /
   *                           \     |      /
   *                             \   |     /
   *                              NetOutput
   *
   * am1, am2, am3, x1, x2, x3 are six sgt slicing op, they will be merged into a function op.
   * After merging {am1, am2, am3, x1, x2, x3}, the graph will look like:
   *                   (Const                    Constant)
   *                     |                          |
   *                PlaceHolder0               PlaceHolder1
   *                     |      \                   |
   *                     |       \                  |
   *                     |        \                 |
   *                     |         \                |
   *                     |          \              /
   *                     \           |            /
   *                      \          |          /
   *                        \        |        /
   *                         FunctionOp(5HD,NCHW,Fz)
   *                            /   |     \
   *                          /     |      \
   *                        /       |       \
   *                 Conv2D(5HD)  am4(NCHW)  Conv2D(Fz)
   *                     \           |         /
   *                       \         |        /
   *                         \       |       /
   *                           \     |      /
   *                             \   |     /
   *                              NetOutput
   *
   * Inside the case operator, the subgraph look like:
   *                      Data    Data   Data
   *                         \     |     /
   *                          \    |    /
   *                         am1  am2 am3
   *                            \  |  /
   *                             X X X (three formatAgnosticOp)
   *                             / | \
   *                           NetOutput
   *
   */
  GraphConstructor test(graph, "", ge::FORMAT_NCHW, ge::DT_FLOAT, shape);
  string fa = "FormatAgnosticOp";
  test.AddOpDesc("conv2d", CONV2D, 3, 1)
      .AddOpDesc("conv2d1", CONV2D, 2, 1)
      .AddOpDesc("x1", fa)
      .AddOpDesc("x2", fa)
      .AddOpDesc("x3", fa)
      .AddOpDesc("am1", fa, 1, 1)
      .AddOpDesc("am2", fa, 1, 1)
      .AddOpDesc("am3", fa, 1, 1)
      .AddOpDesc("am4", fa, 1, 1)

      .SetInput("conv2d:0", "", ge::FORMAT_NC1HWC0)
      .SetInput("conv2d:1", "", ge::FORMAT_FRACTAL_Z, ge::FORMAT_HWCN)
      .SetInput("conv2d:2", "", {12})

      .SetInput("conv2d1:0", "", ge::FORMAT_NC1HWC0)
      .SetInput("conv2d1:1", "", ge::FORMAT_FRACTAL_Z);

  test.SetInput("am1:0", ge::FORMAT_NC1HWC0, "PlaceHolder_0:0", ge::FORMAT_NC1HWC0)
      .SetInput("am2:0", "PlaceHolder_0:0")
      .SetInput("am3:0", ge::FORMAT_FRACTAL_Z, "PlaceHolder_1:0", ge::FORMAT_FRACTAL_Z);

  test.SetInput("x1:0", ge::FORMAT_NC1HWC0, "am1:0", ge::FORMAT_NC1HWC0)
      .SetInput("x2", "am2")
      .SetInput("x3", ge::FORMAT_FRACTAL_Z, "am3", ge::FORMAT_FRACTAL_Z);

  test.SetInput("conv2d:0", ge::FORMAT_NC1HWC0, "x1:0", ge::FORMAT_NC1HWC0);
  test.SetInput("am4:0", "x2:0");
  test.SetInput("conv2d1:1", ge::FORMAT_FRACTAL_Z, "x3:0", ge::FORMAT_FRACTAL_Z);
  ge::NodePtr am1;
  ge::NodePtr am2;
  ge::NodePtr am3;
  test.GetNodeByName("am1", am1);
  test.GetNodeByName("am2", am2);
  test.GetNodeByName("am3", am3);

  ge::NodePtr x1;
  ge::NodePtr x2;
  ge::NodePtr x3;
  test.GetNodeByName("x1", x1);
  test.GetNodeByName("x2", x2);
  test.GetNodeByName("x3", x3);
  ge::AttrUtils::SetInt(x1->GetOpDesc(), ge::ATTR_NAME_THREAD_SCOPE_ID, 13);
  ge::AttrUtils::SetInt(x2->GetOpDesc(), ge::ATTR_NAME_THREAD_SCOPE_ID, 13);
  ge::AttrUtils::SetInt(x3->GetOpDesc(), ge::ATTR_NAME_THREAD_SCOPE_ID, 13);
  ge::AttrUtils::SetInt(am1->GetOpDesc(), ge::ATTR_NAME_THREAD_SCOPE_ID, 13);

  ge::AttrUtils::SetInt(am3->GetOpDesc(), ge::ATTR_NAME_THREAD_SCOPE_ID, 13);
  if (set_thread_scope) {
    ge::AttrUtils::SetInt(am2->GetOpDesc(), ge::ATTR_NAME_THREAD_SCOPE_ID, 13);
  }

  vector<NodePtr> nodes = {am1, am2, am3, x1, x2, x3};
  FFTSPlusGraphOptimizer ffts_plus;
  std::shared_ptr<fe::GraphComm> graph_comm_ptr = nullptr;
  FFTS_MAKE_SHARED(graph_comm_ptr = std::make_shared<fe::GraphComm>(kFFTSPlusCoreName),
      return fe::FAILED);
  FFTS_CHECK(graph_comm_ptr == nullptr, FFTS_LOGE("graphCommPtr is nullptr."), return fe::FAILED);
  ffts_plus.graph_comm_ptr_ = graph_comm_ptr;
  map<string, string> options;
  string pre_soc_version = EngineManager::Instance(kFFTSPlusCoreName).GetSocVersion();
  EngineManager::Instance(kFFTSPlusCoreName).soc_version_ = "ascend910b2";

  std::string path = GetCodeDir() + "/tests/engines/fftseng/config/data/platform_config";
  std::string real_path = RealPath(path);
  fe::PlatformInfoManager::Instance().platform_info_map_.clear();
  fe::PlatformInfoManager::Instance().platform_infos_map_.clear();
  uint32_t init_ret = fe::PlatformInfoManager::Instance().LoadConfigFile(real_path);
  fe::PlatformInfoManager::Instance().opti_compilation_infos_.Init();
  fe::PlatFormInfos platform_infos;
  fe::OptionalInfos opti_compilation_infos;
  std::map<std::string, fe::PlatFormInfos> platform_infos_map;
  platform_infos.Init();
  std::map<std::string, std::string> res;
  res[kFFTSMode] = kFFTSPlus;
  platform_infos.SetPlatformRes(kSocInfo, res);
  platform_infos_map["ascend910b2"] = platform_infos;
  fe::PlatformInfoManager::Instance().platform_infos_map_ = platform_infos_map;

  ffts_plus.graph_comm_ptr_ = graph_comm_ptr;
  ffts_plus.Initialize(options, nullptr);
  EngineManager::Instance(kFFTSPlusCoreName).soc_version_ = pre_soc_version;
  fe::PlatformInfoManager::Instance().platform_infos_map_.clear();
  ge::AttrUtils::SetStr(graph, ge::ATTR_NAME_SESSION_GRAPH_ID, "0_1");

  // Create source graph(the graph above is the sub graph with placeholder and end)
  // In the source graph the input node of am1/am2 is const and am3 is constant
  ComputeGraphPtr src_graph = std::make_shared<ComputeGraph>("src_graph");
  GraphConstructor test2(src_graph, "", ge::FORMAT_NCHW, ge::DT_FLOAT, shape);
  test2.AddOpDesc("const", "Const")
       .AddOpDesc("constant", "Constant");
  ge::NodePtr constant_node;
  test2.GetNodeByName("const", const_node);
  test2.GetNodeByName("constant", constant_node);

  graph->SetExtAttr("part_src_graph", src_graph);
  graph->SetParentGraph(src_graph);

  test.GetNodeByName("PlaceHolder_0", place_holder0);
  test.GetNodeByName("PlaceHolder_1", place_holder1);
  place_holder0->GetOpDesc()->SetExtAttr(ATTR_NAME_PARENT_NODE, const_node);
  place_holder1->GetOpDesc()->SetExtAttr(ATTR_NAME_PARENT_NODE, constant_node);
  std::unordered_set<ge::NodePtr> node_set;
  for (auto &node : nodes) {
    node_set.emplace(node);
  }
  ge::NodePtr part_node = nullptr;
  ffts_plus.TransSingleSubGraph(*graph.get(), nodes, node_set, graph_comm_ptr, part_node);
  (void) ge::AttrUtils::SetInt(part_node->GetOpDesc(), ge::ATTR_NAME_THREAD_SCOPE_ID, 13);
  GraphConstructor::DumpGraph(graph);
  auto sub_graph = src_graph->GetSubgraph("test_sgt_graph_0");
  GraphConstructor::DumpGraph(sub_graph);
  SecondGraphPartition(sub_graph, place_holder0, place_holder1, shape, set_thread_scope);
  GraphConstructor::DumpGraph(graph);
  CacheManager::SetPersistWeightForGraph(*graph);
  GraphConstructor::DumpGraph(sub_graph);
  return ffts::SUCCESS;
}

TEST_F(UTEST_CACHE_PERSISTETNT, converage_01) {
  std::unordered_set<string> types = {"a", "ab", "cd"};
  bool matched = false;
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
  ge::OpDescPtr op = std::make_shared<OpDesc>("test", "cd");
  ge::GeTensorDesc t;
  op->AddInputDesc(t);
  ge::NodePtr node = graph->AddNode(op);

  ge::OpDescPtr const_op = std::make_shared<OpDesc>("const", "Const");
  const_op->AddOutputDesc(t);
  ge::NodePtr const_node = graph->AddNode(const_op);

  ge::GraphUtils::AddEdge(const_node->GetOutDataAnchor(0), node->GetInDataAnchor(0));

  IsNodeSpecificType(types, node, matched);
  EXPECT_EQ(matched, true);

  ge::NodePtr peer_out_node;
  bool ret = IsPeerOutWeight(peer_out_node, 0, peer_out_node);
  EXPECT_EQ(ret, false);


  ret = IsPeerOutWeight(node, 0, peer_out_node);
  EXPECT_EQ(ret, true);
}

TEST_F(UTEST_CACHE_PERSISTETNT, converage_02) {
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
  ge::NodePtr const_node;
  ge::NodePtr place_holder0;
  ge::NodePtr place_holder1;
  EXPECT_EQ(CreateGraphOfFunctionOp1(graph, const_node, place_holder0, place_holder1, GeShape({3, 12, 5, 6})), ffts::SUCCESS);
  for (auto &node : graph->GetAllNodes()) {
    uint32_t thread_scope_id = 0xFFFFFFFF;
    if (node->GetType() == "PartitionedCall") {
      (void)ge::AttrUtils::SetInt(node->GetOpDesc(), ge::ATTR_NAME_THREAD_SCOPE_ID, thread_scope_id);
    }
  }
  CacheManager::SetPersistWeightForGraph(*graph);
}

// PlaceHolder0 connects to two nodes with same thread scope id
TEST_F(UTEST_CACHE_PERSISTETNT, case_01) {
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
  ge::NodePtr const_node;
  ge::NodePtr place_holder0;
  ge::NodePtr place_holder1;

  CreateGraphOfFunctionOp1(graph, const_node, place_holder0, place_holder1, GeShape({3, 12, 5, 6}));
  CreateOptionalInputGraph();

  /* Set data as placeholder for handling cache persist. */
  /* This is a simplified method. */
  auto op_desc = place_holder0->GetOpDesc();
  ge::OpDescUtilsEx::SetType(op_desc, "Const");
  int node_count = 0;
  FFTSPlusGraphOptimizer graph_optimizer;
  graph_optimizer.CacheOptionJudge(*graph.get());
  for (auto &node : graph->GetAllNodes()) {
    CacheManager::HandleCachePersist(node);
  }

  for (auto &node : graph->GetAllNodes()) {
    node_count++;
  }
  int tensor_persist_count = 0;
  for (auto &node : graph->GetAllNodes()) {
    if (node->GetName() == "am1am2am3x1x2x3") {
      uint32_t persist_id = 0;
      int64_t max_cache_size = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kCachePersist, persist_id);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kCachePersistSize, max_cache_size);
      EXPECT_EQ(persist_id, 5);
      EXPECT_EQ(max_cache_size, 4320);

      domi::TaskDef task_def;
      CachePersistTaskBuilder cp;
      domi::FftsPlusTaskDef *ffts_plus_task_def = task_def.mutable_ffts_plus_task();

      Status ret = cp.GenContextDef(node, ffts_plus_task_def);
      EXPECT_EQ(ret, fe::SUCCESS);
    }
    if (node->GetName() == "test_sgt_graph_0/am1" || node->GetName() == "test_sgt_graph_0/am2") {
      uint32_t tensor_persist_id = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc()->MutableInputDesc(0), kCachePersist, tensor_persist_id);
      EXPECT_EQ(tensor_persist_id, 5);
      tensor_persist_count++;
    }
  }
  EXPECT_EQ(tensor_persist_count, 2);
  EXPECT_EQ(node_count, 16);
}

// PlaceHolder0 connects to only one sgt sliced node, so it
// does not need to do cache persistetent
TEST_F(UTEST_CACHE_PERSISTETNT, case_02) {
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
  ge::NodePtr const_node;
  ge::NodePtr place_holder0;
  ge::NodePtr place_holder1;

  CreateGraphOfFunctionOp1(graph, const_node, place_holder0, place_holder1, GeShape({3, 12, 5, 6}), false);

  vector<uint32_t> persist_scope_ids;
  vector<uint32_t> expect = {};
  (void)ge::AttrUtils::GetListInt(const_node->GetOpDesc(), kCachePersistScopeIds, persist_scope_ids);
  EXPECT_EQ(persist_scope_ids, expect);


  /* Set data as placeholder for handling cache persist. */
  /* This is a simplified method. */
  auto op_desc = place_holder0->GetOpDesc();
  ge::OpDescUtilsEx::SetType(op_desc, "Const");
  int node_count = 0;
  FFTSPlusGraphOptimizer graph_optimizer;
  graph_optimizer.CacheOptionJudge(*graph.get());
  for (auto &node : graph->GetAllNodes()) {
    CacheManager::HandleCachePersist(node);
  }

  for (auto &node : graph->GetAllNodes()) {
    node_count++;
  }
  int tensor_persist_count = 0;
  for (auto &node : graph->GetAllNodes()) {
    if (node->GetName() == "am1am2am3x1x2x3") {
      uint32_t persist_id = 0;
      int64_t max_cache_size = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kCachePersist, persist_id);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kCachePersistSize, max_cache_size);
      EXPECT_EQ(persist_id, 0);
      EXPECT_EQ(max_cache_size, 0);

      domi::TaskDef task_def;
      CachePersistTaskBuilder cp;
      domi::FftsPlusTaskDef *ffts_plus_task_def = task_def.mutable_ffts_plus_task();

      Status ret = cp.GenContextDef(node, ffts_plus_task_def);
      EXPECT_EQ(ret, fe::FAILED);
    }
    if (node->GetName() == "test_sgt_graph_0/am1" || node->GetName() == "test_sgt_graph_0/am2") {
      uint32_t tensor_persist_id = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc()->MutableInputDesc(0), kCachePersist, tensor_persist_id);
      EXPECT_EQ(tensor_persist_id, 0);
      tensor_persist_count++;
    }
  }
  EXPECT_EQ(node_count, 16);
}

// PlaceHolder0 connects to two nodes with same thread scope id
TEST_F(UTEST_CACHE_PERSISTETNT, test_max_cache_persistent_size) {
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
  ge::NodePtr const_node;
  ge::NodePtr place_holder0;
  ge::NodePtr place_holder1;

  CreateGraphOfFunctionOp1(graph, const_node, place_holder0, place_holder1, GeShape({300, 120, 500, 600}));

  /* Set data as placeholder for handling cache persist. */
  /* This is a simplified method. */
  auto op_desc = place_holder0->GetOpDesc();
  ge::OpDescUtilsEx::SetType(op_desc, "Const");
  int node_count = 0;
  FFTSPlusGraphOptimizer graph_optimizer;
  graph_optimizer.CacheOptionJudge(*graph.get());
  for (auto &node : graph->GetAllNodes()) {
    CacheManager::HandleCachePersist(node);
  }

  for (auto &node : graph->GetAllNodes()) {
    node_count++;
  }
  int tensor_persist_count = 0;
  for (auto &node : graph->GetAllNodes()) {
    if (node->GetName() == "am1am2am3x1x2x3") {
      uint32_t persist_id = 0;
      int64_t max_cache_size = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kCachePersist, persist_id);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kCachePersistSize, max_cache_size);
      EXPECT_EQ(persist_id, 5);
      EXPECT_EQ(max_cache_size, 100663296);

      domi::TaskDef task_def;
      CachePersistTaskBuilder cp;
      domi::FftsPlusTaskDef *ffts_plus_task_def = task_def.mutable_ffts_plus_task();

      Status ret = cp.GenContextDef(node, ffts_plus_task_def);
      EXPECT_EQ(ret, fe::SUCCESS);
    }
    if (node->GetName() == "test_sgt_graph_0/am1" || node->GetName() == "test_sgt_graph_0/am2") {
      uint32_t tensor_persist_id = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc()->MutableInputDesc(0), kCachePersist, tensor_persist_id);
      EXPECT_EQ(tensor_persist_id, 5);
      tensor_persist_count++;
    }
  }
  EXPECT_EQ(tensor_persist_count, 2);
  EXPECT_EQ(node_count, 16);
}


// PlaceHolder0 connects to two nodes with same thread scope id
TEST_F(UTEST_CACHE_PERSISTETNT, test_max_cache_persistent_size_2) {
  ComputeGraphPtr graph = std::make_shared<ComputeGraph>("test");
  ge::NodePtr const_node;
  ge::NodePtr place_holder0;
  ge::NodePtr place_holder1;

  CreateGraphOfFunctionOp1(graph, const_node, place_holder0, place_holder1, GeShape({64, 128, 256, 12}));

  /* Set data as placeholder for handling cache persist. */
  /* This is a simplified method. */
  auto op_desc = place_holder0->GetOpDesc();
  ge::OpDescUtilsEx::SetType(op_desc, "Const");
  int node_count = 0;
  FFTSPlusGraphOptimizer graph_optimizer;
  graph_optimizer.CacheOptionJudge(*graph.get());
  for (auto &node : graph->GetAllNodes()) {
    CacheManager::HandleCachePersist(node);
  }

  for (auto &node : graph->GetAllNodes()) {
    node_count++;
  }
  int tensor_persist_count = 0;
  for (auto &node : graph->GetAllNodes()) {
    if (node->GetName() == "am1am2am3x1x2x3") {
      uint32_t persist_id = 0;
      int64_t max_cache_size = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kCachePersist, persist_id);
      (void)ge::AttrUtils::GetInt(node->GetOpDesc(), kCachePersistSize, max_cache_size);
      EXPECT_EQ(persist_id, 5);
      EXPECT_EQ(max_cache_size, 201326592 >> 1);

      domi::TaskDef task_def;
      CachePersistTaskBuilder cp;
      domi::FftsPlusTaskDef *ffts_plus_task_def = task_def.mutable_ffts_plus_task();

      Status ret = cp.GenContextDef(node, ffts_plus_task_def);
      EXPECT_EQ(ret, fe::SUCCESS);
    }
    if (node->GetName() == "test_sgt_graph_0/am1" || node->GetName() == "test_sgt_graph_0/am2") {
      uint32_t tensor_persist_id = 0;
      (void)ge::AttrUtils::GetInt(node->GetOpDesc()->MutableInputDesc(0), kCachePersist, tensor_persist_id);
      EXPECT_EQ(tensor_persist_id, 5);
      tensor_persist_count++;
    }
  }
  EXPECT_EQ(tensor_persist_count, 2);
  EXPECT_EQ(node_count, 16);
}
