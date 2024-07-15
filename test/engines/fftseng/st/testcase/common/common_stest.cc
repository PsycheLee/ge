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

#define private public
#define protected public
#include "engine/fftsplus_engine.h"
#include "engine/engine_manager.h"
#undef private
#undef protected

using namespace std;
using namespace ffts;
using namespace ge;

class FFTSPlusCommonSTEST : public testing::Test {
 protected:
  void SetUp() {
  }

  void TearDown() {
  }
};

TEST_F(FFTSPlusCommonSTEST, converage_01) {
  std::unordered_set<string> types = {CONSTANT};
  bool matched = false;
  ge::ComputeGraphPtr graph = std::make_shared<ge::ComputeGraph>("test");
  ge::OpDescPtr op = std::make_shared<ge::OpDesc>("test_op", DATA);
  ge::AttrUtils::SetInt(op, "_parent_node_index", 0);
  auto node = graph->AddNode(op);
  IsNodeSpecificType(types, node, matched);
}
 
