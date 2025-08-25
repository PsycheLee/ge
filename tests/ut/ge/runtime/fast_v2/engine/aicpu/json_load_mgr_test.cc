/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#define private public
#include "aicpu/kernel/aicpu_json_load_manager.h"
#undef private

using namespace std;
using namespace gert;
class TEST_JSON_LOAD_MGR_UT : public testing::Test {};

TEST_F(TEST_JSON_LOAD_MGR_UT, TestJsonLoadManager) {
  JsonLoadManger json_manager;
  JsonLoadManger::soc_version_ = "";
  json_manager.SetSuportedNewLaunchFlag();
  EXPECT_EQ(JsonLoadManger::is_supported_newlaunch_, true);
  std::string tf_ops_json = "tf_kernel.json";
  EXPECT_EQ(json_manager.LoadTfBinaryFromJson(tf_ops_json), ge::GRAPH_SUCCESS);
  std::string aicpu_ops_json = "aicpu_kernel.json";
  EXPECT_EQ(json_manager.LoadAicpuBinaryFromJson(aicpu_ops_json), ge::GRAPH_SUCCESS);
}

