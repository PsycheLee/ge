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
#include "rts_engine.h"
#include "graph/compute_graph.h"
#include "op.h"
#include "rt_log.h"
 
using namespace testing;
using namespace ge;
using std::string;
 
namespace cce {
namespace runtime {
 
class RtsEngineTest : public testing::Test {
protected:
    static void SetUpTestCase()
    {
        std::cout << "RtsEngineTest SetUPTestCase" << std::endl;
    }
 
    static void TearDownTestCase()
    {
        std::cout << "RtsEngineTest Tear Down" << std::endl;
    }
 
    virtual void SetUp()
    {
         std::cout << "RtsEngineTest SetUP" << std::endl;
    }
 
    virtual void TearDown()
    {
    }
};
 
TEST_F(RtsEngineTest, TestInitialize)
{
    std::map<string, string> options;
    ASSERT_EQ(Initialize(options), SUCCESS);
}
 
TEST_F(RtsEngineTest, TestGetOpsKernelInfoStores)
{
    std::map<std::string, OpsKernelInfoStorePtr> opsKernelMap;
    GetOpsKernelInfoStores(opsKernelMap);
    ASSERT_NE(opsKernelMap.size(), 0);
}
 
TEST_F(RtsEngineTest, TestGetGraphOptimizerObjs)
{
    std::map<std::string, GraphOptimizerPtr> graphOptimizers;
    GetGraphOptimizerObjs(graphOptimizers);
    ASSERT_NE(graphOptimizers.size(), 0);
}
 
TEST_F(RtsEngineTest, TestFinalize)
{
    ASSERT_EQ(Finalize(), 0U);
}
 
}
}