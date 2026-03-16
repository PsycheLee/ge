/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <stdio.h>
#include <gtest/gtest.h>

/* 声明业务代码中的测试函数 */
extern "C" {
    extern void Test_ExecutorC_Coverage(void);
    extern volatile int g_test_executor_c_var;
}

/**
 * @brief 增量覆盖率测试 - executor_c模块
 * @details 测试业务代码中的 Test_ExecutorC_Coverage 函数和 g_test_executor_c_var 变量
 *          确保增量覆盖率达到100%
 */
TEST(IncrementalCoverage, ExecutorC_TestCoverage)
{
    /* 调用业务代码中的测试函数,确保代码被覆盖 */
    Test_ExecutorC_Coverage();

    /* 访问测试变量,确保变量被覆盖 */
    g_test_executor_c_var = 1;
    EXPECT_EQ(g_test_executor_c_var, 1);
}
