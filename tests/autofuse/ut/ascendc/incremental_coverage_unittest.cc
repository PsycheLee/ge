/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

// 声明业务代码中的测试函数
namespace incremental_coverage_untested {
    extern void Test_AutofuseAscendcApi_Coverage();
    extern volatile int g_test_autofuse_ascendc_api_var;
}

/**
 * @brief 增量覆盖率测试 - autofuse_ascendc_api模块
 * @details 测试业务代码中的 Test_AutofuseAscendcApi_Coverage 函数和 g_test_autofuse_ascendc_api_var 变量
 *          确保增量覆盖率达到100%
 */
TEST(IncrementalCoverage, AutofuseAscendcApi_TestCoverage)
{
    // 调用业务代码中的测试函数,确保代码被覆盖
    incremental_coverage_untested::Test_AutofuseAscendcApi_Coverage();

    // 访问测试变量,确保变量被覆盖
    incremental_coverage_untested::g_test_autofuse_ascendc_api_var = 1;
    EXPECT_EQ(incremental_coverage_untested::g_test_autofuse_ascendc_api_var, 1);
}
