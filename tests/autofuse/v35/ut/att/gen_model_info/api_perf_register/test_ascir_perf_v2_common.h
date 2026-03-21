/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TEST_ASCIR_PERF_V2_COMMON_H_
#define TEST_ASCIR_PERF_V2_COMMON_H_

#include <iostream>
#include "gtest/gtest.h"
#include "graph/ascendc_ir/ascir_registry.h"
#include "compiler/graph/optimize/autofuse/v35/att/api_perf_register/perf_param_v2.h"
#include "ascir/generator/v2_ascir_att_impl.h"
#include "api_perf_register/api_perf_factory.h"
#include "../../../../../ut/att/testcase/gen_model_info/api_perf_register/runtime_stub.h"
#include "common/platform_context.h"
#include "api_perf_register/utils/api_perf_utils.h"
#include "graph_construct_utils.h"

using namespace att;
using namespace ge::sym;
using namespace ge::ascir;

class UTestAscirPerfV2 : public ::testing::Test {
public:
  static ge::RuntimeStubV2Common stub_v_2;
  static void TearDownTestCase()
  {
    ge::RuntimeStub::UnInstall(&stub_v_2);
    ge::PlatformContext::GetInstance().Reset();
    std::cout << "Test end." << std::endl;
  }
  static void SetUpTestCase()
  {
    ge::RuntimeStub::Install(&stub_v_2);
    ge::PlatformContext::GetInstance().Reset();
    std::cout << "Test begin." << std::endl;
  }
  void SetUp() override
  {
    setenv("ASCEND_GLOBAL_LOG_LEVEL", "0", 1);
    setenv("ASCEND_SLOG_PRINT_TO_STDOUT", "1", 1);
  }
  void TearDown() override
  {
  }
};

inline ge::RuntimeStubV2Common UTestAscirPerfV2::stub_v_2;

#endif  // TEST_ASCIR_PERF_V2_COMMON_H_
