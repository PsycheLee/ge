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
#include <vector>

#include "macro_utils/dt_public_scope.h"
#include "plugin/engine/dnnengines.h"
#include "macro_utils/dt_public_unscope.h"

using namespace std;
using namespace testing;

namespace ge {

class UtestDnnengines : public testing::Test {
 protected:
  void SetUp() {
  }
  void TearDown() {
  }
};

TEST_F(UtestDnnengines, Normal) {
    auto p1 = std::make_shared<AICoreDNNEngine>("name");
    auto p2 = std::make_shared<VectorCoreDNNEngine>("name");
    auto p3 = std::make_shared<AICpuDNNEngine>("name");
    auto p4 = std::make_shared<AICpuTFDNNEngine>("name");
    auto p5 = std::make_shared<GeLocalDNNEngine>("name");
    auto p6 = std::make_shared<HostCpuDNNEngine>("name");
    auto p7 = std::make_shared<RtsDNNEngine>("name");
    auto p8 = std::make_shared<HcclDNNEngine>("name");
    auto p9 = std::make_shared<FftsPlusDNNEngine>("name");
    auto p10 = std::make_shared<DSADNNEngine>("name");
    auto rts_fftsplus = std::make_shared<RtsFftsPlusDNNEngine>("RTS_FFTS_PLUS");
    auto aicpu_fftsplus = std::make_shared<AICpuFftsPlusDNNEngine>("AICPU_FFTS_PLUS");
    auto aicpu_ascend_fftsplus = std::make_shared<AICpuAscendFftsPlusDNNEngine>("AICPU_ASCEND_FFTS_PLUS");
}



} // namespace ge
