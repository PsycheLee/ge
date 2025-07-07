/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>

#include "macro_utils/dt_public_scope.h"
#include "dflow/compiler/partition/parallel_partition/parallel_option_parser.h"
#include "graph/partition/base_partitioner.h"
#include "framework/common/types.h"
#include "graph/normal_graph/compute_graph_impl.h"
#include "ge_graph_dsl/graph_dsl.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/manager/graph_manager.h"
#include "graph/ge_context.h"
#include "exec_runtime/execution_runtime.h"
#include "depends/mmpa/src/mmpa_stub.h"

namespace ge {
namespace {
// defined for parallel option
const char_t *const kAutoParallel = "auto";
const char_t *const kTensorParallelOption = "tensor_parallel_option";
const char_t *const kTensorParallelSize = "tensor_parallel_size";
const char_t *const kInterBatchFlowNum = "inter_batch_flow_num";
void *mock_handle = nullptr;
void *mock_method = nullptr;
}

class MockMmpa : public MmpaStubApiGe {
 public:
  void *DlOpen(const char *file_name, int32_t mode) override {
    return mock_handle;
  }
  void *DlSym(void *handle, const char *func_name) override {
    return mock_method;
  }
  int32_t DlClose(void *handle) override {
    return 0;
  }
};

class UtestTensorParallelPartition : public testing::Test {
 protected:
  void SetUp() {
    ExecutionRuntime::handle_ = (void*)0x12345678;
    MmpaStub::GetInstance().SetImpl(std::make_shared<MockMmpa>());
  }

  void TearDown() {
    ExecutionRuntime::handle_ = nullptr;
    mock_handle = nullptr;
    mock_method = nullptr;
  }
};

TEST_F(UtestTensorParallelPartition, Tensor_parallel_option_test) {
  char path[MMPA_MAX_PATH];
  realpath("../tests/ut/ge/partition/data/graph_parallel_option_auto_config.json", path);
  std::cout << path << std::endl;
  std::map<std::string, std::string> options_map;
  options_map.emplace(std::string(GRAPH_PARALLEL_OPTION_PATH), std::string(path));
  options_map.emplace(std::string(ENABLE_GRAPH_PARALLEL), "1");
  GetThreadLocalContext().SetGraphOption(options_map);
  ParallelOptionParser parallel_option_parser;
  EXPECT_EQ(parallel_option_parser.ParseFromOption(), SUCCESS);
  std::map<std::string, std::string> options;
  parallel_option_parser.GetOptions(0, options);
  EXPECT_EQ(options[kTensorParallelSize], "8");
  EXPECT_EQ(options[kInterBatchFlowNum], "2");
  EXPECT_EQ(parallel_option_parser.GetTensorParallelGraphOption().is_auto, true);
  EXPECT_EQ(parallel_option_parser.GetGraphParallelOption().is_auto, true);
}
} // namespace ge
