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
#include "jit_execution/utils/guarded_execution_point_util.h"
#include "eager_style_graph_builder/esb_funcs.h"
#include "eager_style_graph_builder/esb_graph.h"
#include "eager_style_graph_builder/all_ops_cpp.h"
#include "ge_running_env/dir_env.h"
#include "stub/gert_runtime_stub.h"
#include "common_setup.h"
#include "mmpa/mmpa_api.h"
#include "graph_utils_ex.h"
#include "graph/optimize/symbolic/infer_symbolic_shape/symbolic_shape_symbolizer.h"
#include "dflow/compiler/model/flow_model_cache.h"
#include "slice_result_mocker.h"
#include "init/gelib.h"
#undef private
#undef protected
using namespace ge;

Status GenDirectory(const std::string &dir_path) {
  if (mmAccess(dir_path.c_str()) != EN_OK) { // construct the root dir for the user_graph
    system(("mkdir -p " + dir_path).c_str());
  }
  return SUCCESS;
}

void DeleteDirectory(const std::string &dir_path) {
  if (mmAccess(dir_path.c_str()) == EN_OK) { // construct the root dir for the user_graph
    system(("rm -rf " + dir_path).c_str());
  }
}

class CompiledModelCacheUT : public ::testing::Test {
protected:
  static void SetUpTestSuite() {
    DirEnv::GetInstance().InitDir();
  }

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
	                                           {"ge.graph_key", user_graph_key_}};
  map<std::string, std::string> graph_options_ = {{"ge.graph_key", user_graph_key_}};
};

