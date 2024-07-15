/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <gtest/gtest.h>
#include <gmock/gmock.h>

#include "external/ge/ge_data_flow_api.h"

using namespace std;
using namespace testing;

namespace ge {
class DataFlowInfoTest : public Test {};

TEST_F(DataFlowInfoTest, SetUserData_Failed_InvalidParams) {
  DataFlowInfo info;
  ASSERT_EQ(info.SetUserData(nullptr, 0U), ACL_ERROR_GE_PARAM_INVALID);
  int8_t user_data[65];
  ASSERT_EQ(info.SetUserData(user_data, 0U), ACL_ERROR_GE_PARAM_INVALID);
  ASSERT_EQ(info.SetUserData(user_data, 65U), ACL_ERROR_GE_PARAM_INVALID);
}

TEST_F(DataFlowInfoTest, GetUserData_Failed_InvalidParams) {
  DataFlowInfo info;
  ASSERT_EQ(info.GetUserData(nullptr, 0U), ACL_ERROR_GE_PARAM_INVALID);
  int8_t user_data[65];
  ASSERT_EQ(info.GetUserData(user_data, 0U), ACL_ERROR_GE_PARAM_INVALID);
  ASSERT_EQ(info.GetUserData(user_data, 65U), ACL_ERROR_GE_PARAM_INVALID);
}
}  // namespace ge
