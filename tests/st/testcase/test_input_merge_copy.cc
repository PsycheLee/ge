/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "utils/graph_factory.h"
#include <gtest/gtest.h>
#include <map>
#include "external/ge/ge_api.h"
#include "utils/synchronizer.h"
#include "ge_running_env/tensor_utils.h"
#include "utils/tensor_adapter.h"
#include "graph/utils/graph_utils.h"
#include "mmpa/mmpa_api.h"
#include "init_ge.h"

namespace ge {
class InputMergeCopy : public testing::Test {
 protected:
  void SetUp() override {
    char_t npu_collect_path[MMPA_MAX_PATH] = "valid_path";
    mmSetEnv("NPU_COLLECT_PATH", &npu_collect_path[0U], MMPA_MAX_PATH);
    ReInitGe();
  }
  void TearDown() override {
    unsetenv("DUMP_GE_GRAPH");
    remove("valid_path");
  }
};

TEST_F(InputMergeCopy, InputMergeCopy) {
  std::map<AscendString, AscendString> options;
  options["ge.exec.input_fusion_size"] = "1024";
  Session sess(options);

  auto g1 = GraphFactory::BuildInputMergeCopyGraph();
  EXPECT_EQ(sess.AddGraph(1, g1), SUCCESS);

  // input fusion size: 1024, data1, refdata1 merged copy(h2h2d), data0, data2 non-merge-copy(h2d)
  std::vector<ge::Tensor> g1_inputs;
  g1_inputs.emplace_back(TensorAdapter::AsTensor(*GenerateTensor({8, 3, 16, 16})));  // data0, 24608
  g1_inputs.emplace_back(TensorAdapter::AsTensor(*GenerateTensor({2, 2, 3, 2})));    // data1, 128
  g1_inputs.emplace_back(TensorAdapter::AsTensor(*GenerateTensor({8, 3, 16, 16})));  // data2, 24608
  g1_inputs.emplace_back(TensorAdapter::AsTensor(*GenerateTensor({2, 2, 3, 2})));    // refdata1, 128

  Synchronizer sync;
  Status run_ret;
  auto ret = sess.RunGraphAsync(1, g1_inputs, [&run_ret, &sync](Status result, std::vector<ge::Tensor> &) {
    run_ret = result;
    sync.OnDone();
  });
  EXPECT_EQ(ret, SUCCESS);
  sync.WaitFor(10);
  EXPECT_EQ(run_ret, SUCCESS);
}
}
