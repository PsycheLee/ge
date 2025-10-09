/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "graph/op_desc.h"
#include "register/hidden_inputs_func_registry.h"
#include <gtest/gtest.h>
#include <memory>
namespace ge {
ge::graphStatus HcomHiddenInputsFunc(const ge::OpDescPtr &op_desc, std::vector<void *> &addr) {
  addr.push_back(reinterpret_cast<void *>(0xf1));
  return ge::GRAPH_SUCCESS;
}
class HiddenInputsFuncRegistryUnittest : public testing::Test {};

TEST_F(HiddenInputsFuncRegistryUnittest, HcomHiddenFuncRegisterSuccess_Test) {
  EXPECT_EQ(ge::HiddenInputsFuncRegistry::GetInstance().FindHiddenInputsFunc(ge::HiddenInputsType::HCOM), nullptr);
  REG_HIDDEN_INPUTS_FUNC(ge::HiddenInputsType::HCOM, HcomHiddenInputsFunc);
  ge::GetHiddenAddrs func = nullptr;
  func = ge::HiddenInputsFuncRegistry::GetInstance().FindHiddenInputsFunc(ge::HiddenInputsType::HCOM);
  EXPECT_EQ(func, HcomHiddenInputsFunc);
  const ge::OpDescPtr op_desc = std::make_shared<ge::OpDesc>();
  std::vector<void *> res;
  EXPECT_EQ(func(op_desc, res), ge::GRAPH_SUCCESS);
  EXPECT_EQ(reinterpret_cast<uint64_t>(res[0U]), 0xf1);
}
}  // namespace ge
