/**
 * Copyright 2019-2024 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <gtest/gtest.h>
#include "fe_llt_utils.h"
#include <nlohmann/json.hpp>
#define protected public
#define private public
#include "trace_handle_manager/trace_handle_manager.h"
#undef private
#undef protected
#include "trace_handle_manager/trace_msg/compile_process_trace_msg.h"
#include "trace_handle_manager/trace_msg/long_time_trace_msg.h"

using namespace std;
using namespace fe;

class TraceHandleManagerSTest : public testing::Test
{
protected:
  static void SetUpTestCase() {
    cout << "TraceHandleManagerSTest SetUp" << endl;
  }

  static void TearDownTestCase() {
    cout << "TraceHandleManagerSTest TearDown" << endl;
    DelJsonFile();
  }
};

TEST_F(TraceHandleManagerSTest, init_case_01) {
  TraceHandleManager handle_manager;
  EXPECT_EQ(handle_manager.Initialize(), SUCCESS);
  EXPECT_EQ(handle_manager.Initialize(), SUCCESS);

  handle_manager.AddSubGraphTraceHandle();
  handle_manager.AddSubGraphTraceHandle();


  handle_manager.SubmitGlobalTrace("Test01");
  handle_manager.SubmitGlobalTrace("Test02");
  handle_manager.SubmitGlobalTrace("");

  TraceMsgBasePtr msg1 = std::make_shared<CompileProcessTraceMsg>(156, 48);
  handle_manager.SubmitGlobalTrace(msg1);
  TraceMsgBasePtr msg2 = std::make_shared<CompileProcessTraceMsg>(86, 0);
  handle_manager.SubmitGlobalTrace(msg2);

  TraceMsgBasePtr msg3 = std::make_shared<LongTimeTraceMsg>(true, 123, "AAA", 346);
  handle_manager.SubmitGlobalTrace(msg3);
  TraceMsgBasePtr msg4 = std::make_shared<LongTimeTraceMsg>(false, 234, "BBB", 486);
  handle_manager.SubmitGlobalTrace(msg4);

  handle_manager.Finalize();
  handle_manager.Finalize();
}
