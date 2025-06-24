/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include <gtest/gtest.h>
#define private public
#define protected public
#include "jit_execution/cache/compiled_model_cache.h"
#include "eager_style_graph_builder/esb_funcs.h"
#include "eager_style_graph_builder/esb_graph.h"
#include "eager_style_graph_builder/all_ops_cpp.h"
#include "ge_running_env/dir_env.h"
#include "stub/gert_runtime_stub.h"
#include "common_setup.h"
#include "mmpa/mmpa_api.h"
#include "graph_utils_ex.h"
#include "graph/optimize/symbolic/infer_symbolic_shape/symbolic_shape_symbolizer.h"
#include "compiler/pne/model/flow_model_cache.h"
#include "slice_result_mocker.h"
#undef private
#undef protected
using namespace ge;

void GenDirectory(const std::string &dir_path) {
  if (mmAccess(dir_path.c_str()) != EN_OK) { // construct the root dir for the user_graph
    system(("mkdir -p " + dir_path).c_str());
  }
}

void DeleteDirectory(const std::string &dir_path) {
  if (mmAccess(dir_path.c_str()) == EN_OK) { // construct the root dir for the user_graph
    system(("rm -rf " + dir_path).c_str());
  }
}

class CompiledModelCacheUT : public ::testing::Test {
protected:
  void SetUp() override {
    CommonSetupUtil::CommonSetup();
    VarManager::Instance(0)->Init(0, 0, 0, 0);
    GetThreadLocalContext().SetSessionOption({});
    GetThreadLocalContext().SetGraphOption({});

    SliceResultMocker::InitGtGraph();
    DeleteDirectory(cache_dir_);  // clean old results
    GenDirectory(cache_dir_);
  }

  void TearDown() override {
    VarManager::Instance(0)->Destory();
    CommonSetupUtil::CommonTearDown();
  }

  std::string cache_dir_ = "./build_cache_dir";

  std::string user_graph_key_ = "user_graph_key";

  uint32_t user_graph_id_ = 1234u;

  ComputeGraphPtr user_graph_ = SliceResultMocker::GenGraph("user_graph");

  map<std::string, std::string> global_options_ = {{"ge.graph_compiler_cache_dir", cache_dir_},
                                                      {"ge.runFlag", "0"}};
  map<std::string, std::string> graph_options_ = {{"ge.graph_key", user_graph_key_}};
};

TEST_F(CompiledModelCacheUT, check_add_gep_graph_key) {
  uint64_t session_id = 0;
  InnerSession session(session_id, {});
  EXPECT_EQ(session.Initialize(), ge::SUCCESS);
  CompileContext context(session);

  CompiledModelCache cmc(user_graph_id_, context, session);
  const auto ep = new ExecutionPoint(1, nullptr, nullptr);
  const auto gep0 = new GuardedExecutionPoint(ep);
  const auto *gep1 = new GuardedExecutionPoint(ep);
  EXPECT_EQ(cmc.AddGuardedExecutionPointGraphKey(gep0), ge::SUCCESS);
  EXPECT_EQ(cmc.AddGuardedExecutionPointGraphKey(gep1), ge::SUCCESS);

  EXPECT_EQ(session.Finalize(), ge::SUCCESS);
  delete ep;
  delete gep0;
  delete gep1;
}

TEST_F(CompiledModelCacheUT, check_get_gep_graph_key) {
  uint64_t session_id = 0;
  InnerSession session(session_id, {});
  EXPECT_EQ(session.Initialize(), ge::SUCCESS);
  CompileContext context(session);

  int64_t slice_graph_id = 1;
  std::string gep_graph_key_prefix_gt = user_graph_key_ + "_" + std::to_string(slice_graph_id) + "_";
  auto graph = std::unique_ptr<EsbGraph, void (*)(EsbGraph *)>(EsCreateGraph("Hello"), EsDestroyGraph);
  const auto ge_graph = std::unique_ptr<Graph>(static_cast<Graph *>(EsBuildGraph(graph.get())));

  EXPECT_EQ(session.AddGraph(user_graph_id_,
    *ge_graph, {{"ge.graph_key", user_graph_key_},
    {"ge.graph_compiler_cache_dir", cache_dir_}}), ge::SUCCESS);

  CompiledModelCache cmc(user_graph_id_, context, session);

  auto ep = new ExecutionPoint(slice_graph_id, nullptr, nullptr);
  auto gep0 = new GuardedExecutionPoint(ep);
  EXPECT_EQ(cmc.AddGuardedExecutionPointGraphKey(gep0), ge::SUCCESS);

  std::string gep_graph_key;
  EXPECT_EQ(cmc.GetGuardedExecutionPointGraphKey(gep0, gep_graph_key), ge::SUCCESS);
  EXPECT_EQ(gep_graph_key.rfind(gep_graph_key_prefix_gt, 0), 0);
  EXPECT_EQ(session.Finalize(), ge::SUCCESS);

  delete ep;
  delete gep0;
}

TEST_F(CompiledModelCacheUT, check_emplace_gep_option) {
  uint64_t session_id = 0;
  InnerSession session(session_id, {});
  EXPECT_EQ(session.Initialize(), ge::SUCCESS);
  CompileContext context(session);

  constexpr int64_t slice_graph_id = 1;
  const std::string gep_graph_key_prefix_gt = user_graph_key_ + "_" + std::to_string(slice_graph_id) + "_";
  const auto graph = std::unique_ptr<EsbGraph, void (*)(EsbGraph *)>(EsCreateGraph("Hello"), EsDestroyGraph);
  const auto ge_graph = std::unique_ptr<Graph>(static_cast<Graph *>(EsBuildGraph(graph.get())));

  EXPECT_EQ(session.AddGraph(user_graph_id_, *ge_graph,
    {{"ge.graph_key", user_graph_key_},
    {"ge.graph_compiler_cache_dir", cache_dir_}}), ge::SUCCESS);

  CompiledModelCache cmc(user_graph_id_, context, session);

  ExecutionPoint *ep = new ExecutionPoint(slice_graph_id, nullptr, nullptr);
  GuardedExecutionPoint *gep0 = new GuardedExecutionPoint(ep);
  EXPECT_EQ(cmc.AddGuardedExecutionPointGraphKey(gep0), ge::SUCCESS);

  std::map<std::string, std::string> options;
  EXPECT_EQ(cmc.EmplaceGuardedExecutionPointOption(gep0, options), ge::SUCCESS);
  EXPECT_NE(options.find("ge.graph_key"), options.end());
  EXPECT_NE(options.find("ge.graph_compiler_cache_dir"), options.end());

  std::string gep_graph_key = options["ge.graph_key"];
  EXPECT_EQ(gep_graph_key.rfind(gep_graph_key_prefix_gt, 0), 0);

  delete ep;
  delete gep0;
  EXPECT_EQ(session.Finalize(), ge::SUCCESS);
}

/*
 * Construct a UT with 2 EPs, each with 2 GEPs and their corresponding files, to see whether
 * the EO/EP/GEPs can be correctly loaded
 */
TEST_F(CompiledModelCacheUT, check_restore_cache) {
  dlog_setlevel(0, 1, 0);

  /* initialize the ids, graph_keys and dirs */
  constexpr uint64_t session_id = 0;

  /* generate the mock user_graph */
  auto user_graph_ptr = JitShareGraph::AllNormalNodes();
  const auto compute_graph = GraphUtilsEx::GetComputeGraph(*user_graph_ptr);

  /* construct the cache data structure for testing */
  SliceResultMocker mocker(user_graph_key_, 2, {3, 4});
  mocker.GenSlicingResultFiles(cache_dir_);

  /* init the CMC and start the test */
  InnerSession session(session_id, global_options_);
  EXPECT_EQ(session.Initialize(), ge::SUCCESS);
  EXPECT_EQ(session.AddGraph(user_graph_id_, *user_graph_ptr, graph_options_), ge::SUCCESS);

  CompileContext context(session);
  CompiledModelCache cmc(user_graph_id_, context, session);

  ExecutionOrder order(UserGraph{user_graph_id_, compute_graph});
  EXPECT_EQ(cmc.RestoreCache(order), ge::SUCCESS);

  /* check whether the GuardFunc is correctly loaded */
  mocker.CheckMemObjResult(order, cmc);

  EXPECT_EQ(session.Finalize(), ge::SUCCESS);
  dlog_setlevel(0, 3, 0);
}

/*
 * Construct a UT to see whether
 * the EO/EP/GEPs can be correctly saved to the file system
 */
TEST_F(CompiledModelCacheUT, check_save_sache) {
  dlog_setlevel(0, 1, 0);
  constexpr uint64_t session_id = 0;
  map<std::string, std::string> global_options = {
      {"ge.graph_compiler_cache_dir", cache_dir_},
      {"ge.graph_key", user_graph_key_}
  };
  InnerSession inner_session(session_id, global_options);
  EXPECT_EQ(inner_session.Initialize(), ge::SUCCESS);
  const auto user_compute_graph = SliceResultMocker::GenGraph("user_graph");
  ExecutionOrder order({user_graph_id_, user_compute_graph});
  CompileContext compile_context(inner_session);
  CompiledModelCache cmc(user_graph_id_, compile_context, inner_session); // Init cmc

  // 1. simulate the graph slicing result
  SliceResultMocker mocker(user_graph_key_, 3, {5, 7, 8});
  mocker.GenExecutionOrder(order, cmc, cache_dir_);

  // 2. execute SaveCache
  EXPECT_EQ(cmc.SaveCache(order), ge::SUCCESS);

  // 3. check whether the files are correctly stored
  SliceResultMocker::CheckFileGenResult(order, user_graph_key_, cache_dir_);

  // 4. finalize
  EXPECT_EQ(inner_session.Finalize(), ge::SUCCESS);
  dlog_setlevel(0, 3, 0);
}

/*
 * Construct a UT with the following actions:
 * 1. Construct two EPs, each with two GEPs
 * 2. save the four GEPs to om files
 * 3. Call SaveCache
 * 4. Call RestoreCache
 * 5. Mod one of the EP
 * 6. Call SaveCache
 * 7. Call RestoreCache
 * 8. Check File system and memory results correctness
 */
TEST_F(CompiledModelCacheUT, check_save_and_restore_cache) {
  dlog_setlevel(0, 1, 0);
  auto firstProcess = std::thread([&]() {
    InnerSession inner_session(1, global_options_);
    CompileContext context(inner_session);
    EXPECT_EQ(inner_session.Initialize(), ge::SUCCESS);
    GetThreadLocalContext().SetGraphOption(graph_options_); // mimic AddGraph

    /* 1. simulate the graph slicing result and 2. Save the GEPs to .om files */
    SliceResultMocker mocker(user_graph_key_, 2, {2, 2});
    ExecutionOrder order(UserGraph{user_graph_id_, user_graph_});
    CompiledModelCache cmc(user_graph_id_, context, inner_session); // 初始化编译缓存类
    mocker.GenExecutionOrder(order, cmc, cache_dir_);

    /* 3. Call SaveCache */
    EXPECT_EQ(cmc.SaveCache(order), ge::SUCCESS);
    EXPECT_EQ(inner_session.Finalize(), ge::SUCCESS);
  });
  firstProcess.join();

  auto secondProcess = std::thread([&]() {
    InnerSession inner_session(1, global_options_);
    CompileContext context(inner_session);
    EXPECT_EQ(inner_session.Initialize(), ge::SUCCESS);
    GetThreadLocalContext().SetGraphOption(graph_options_); // mimic AddGraph
    ExecutionOrder order(UserGraph{user_graph_id_, user_graph_});
    CompiledModelCache cmc(user_graph_id_, context, inner_session);

    /* 4. Call RestoreCache */
    EXPECT_EQ(cmc.RestoreCache(order), ge::SUCCESS);

    /* 5. Mod one of the EP, the first EP now adds a new GEP */
    auto &mod_ep = *order.slice_graphs_[0];
    auto new_gep = SliceResultMocker::GenGEP(mod_ep, cmc, cache_dir_);
    mod_ep.models_.cache_models_.emplace_back(new_gep);

    /* 6. Call SaveCache */
    EXPECT_EQ(cmc.SaveCache(order), ge::SUCCESS);
    EXPECT_EQ(inner_session.Finalize(), ge::SUCCESS);
  });
  secondProcess.join();

  auto thirdProcess = std::thread([&]() {
    InnerSession inner_session(1, global_options_);
    CompileContext context(inner_session);
    EXPECT_EQ(inner_session.Initialize(), ge::SUCCESS);
    GetThreadLocalContext().SetGraphOption(graph_options_); // mimic AddGraph
    ExecutionOrder order(UserGraph{user_graph_id_, user_graph_});
    CompiledModelCache cmc(user_graph_id_, context, inner_session); // for restore and save

    /* 7. Call RestoreCache */
    EXPECT_EQ(cmc.RestoreCache(order), ge::SUCCESS);

    /* 8. Check the memory and file results */
    EXPECT_EQ(order.slice_graphs_.size(), 2);
    EXPECT_EQ(order.slice_graphs_[0]->models_.cache_models_.size(), 3);
    EXPECT_EQ(order.slice_graphs_[1]->models_.cache_models_.size(), 2);
    SliceResultMocker::CheckMemObjResult(order, cmc);
    SliceResultMocker::CheckFileGenResult(order, user_graph_key_, cache_dir_);
    EXPECT_EQ(inner_session.Finalize(), ge::SUCCESS);
  });
  thirdProcess.join();
  dlog_setlevel(0, 3, 0);
}
