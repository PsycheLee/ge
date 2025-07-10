/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include <vector>

#include "framework/common/op/ge_op_utils.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "macro_utils/dt_public_scope.h"
#include "dflow/compiler/partition/parallel_partition/parallel_option_parser.h"
#include "plugin/graph_optimize/mdat_graph_optimize_plugin.h"
#include "macro_utils/dt_public_unscope.h"
#include "depends/mmpa/src/mmpa_stub.h"

using namespace std;
using namespace testing;

namespace ge {
namespace {
void *mock_handle = reinterpret_cast<void *>(0xFFFFFFFF);;

Status MdeGraphParallelOptimize(const std::map<std::string, std::string> &options,
                                GraphParallelOption &graph_parallel_option,
                                ComputeGraphPtr &compute_graph) {
  return SUCCESS;
}

Status MdeRecomputeOptimizeV2(ComputeGraphPtr &, const uint64_t) {
  return SUCCESS;
}

Status MdeTopoSortOptimize(ComputeGraphPtr &) {
  return SUCCESS;
}

class MockMmpa : public MmpaStubApiGe {
 public:
  void *DlSym(void *handle, const char *func_name) override {
    if (std::string(func_name) == "MdeParallelOptimize") {
      return (void *) &MdeGraphParallelOptimize;
    }
    if (std::string(func_name) == "MdeRecomputeOptimizeV2") {
      return (void *) &MdeRecomputeOptimizeV2;
    }
    if (std::string(func_name) == "MdeTopoSort") {
      return (void *) &MdeTopoSortOptimize;
    }
    return dlsym(handle, func_name);
  }

  int32_t RealPath(const char *path, char *real_path, int32_t real_path_len) override {
    strncpy(real_path, path, real_path_len);
    return EN_OK;
  }

  void *DlOpen(const char *file_name, int32_t mode) override {
    if (std::string(file_name) == "libmdat.so") {
      return (void *) mock_handle;
    }
    return dlopen(file_name, mode);
  }

  int32_t DlClose(void *handle) override {
    if (handle == mock_handle) {
      return 0;
    }
    return dlclose(handle);
  }
};

class MdatGraphOptimizePluginTest : public testing::Test {
 protected:
  void SetUp() {
    MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  }
  void TearDown() {
    MmpaStub::GetInstance().Reset();
  }
};
}  // namespace

TEST_F(MdatGraphOptimizePluginTest, MdeRecomputeOptimizeV2Success) {
  auto graph = std::make_shared<ComputeGraph>("graph");
  EXPECT_EQ(MdatGraphOptimizePlugin().MdeRecomputeOptimizeV2(graph, 0), SUCCESS);
}

TEST_F(MdatGraphOptimizePluginTest, MdeParallelOptimizeSuccess) {
  auto graph = std::make_shared<ComputeGraph>("graph");
  GraphParallelOption graph_parallel_option;
  EXPECT_EQ(MdatGraphOptimizePlugin().MdeParallelOptimize({}, graph_parallel_option, graph), SUCCESS);
}

TEST_F(MdatGraphOptimizePluginTest, MdeOptimizeGraphSuccess) {
  auto graph = std::make_shared<ComputeGraph>("graph");
  EXPECT_EQ(MdatGraphOptimizePlugin().MdeOptimizeGraph(graph), SUCCESS);
}
} // namespace ge
