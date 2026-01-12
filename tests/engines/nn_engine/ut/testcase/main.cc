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

#include "fe_llt_utils.h"
#include "itf_handler/itf_handler.h"
#include "common/fe_log.h"
#include "common/util/json_util.h"
#include "platform/platform_info.h"
#include "common/configuration.h"
#include "common/platform_utils.h"
#include "platform_info.h"
#include "ge/ge_api_types.h"
#undef private
#undef protected

using namespace std;

int main(int argc, char **argv)
{
  testing::InitGoogleTest(&argc,argv);
  map<string, string> options;
  options.emplace(ge::SOC_VERSION, "Ascend910B1");
  EXPECT_EQ(fe::InitPlatformInfo("Ascend910B1"), 0);
  EXPECT_EQ(Initialize(options), fe::SUCCESS);

  int ret = RUN_ALL_TESTS();
  return ret;
}

