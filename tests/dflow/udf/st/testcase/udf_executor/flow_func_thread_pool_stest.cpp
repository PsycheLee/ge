/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include "gtest/gtest.h"
#include "mockcpp/mockcpp.hpp"
#include <atomic>
#include "seccomp.h"
#include "flow_func/flow_func_defines.h"
#define private public
#include "config/global_config.h"
#include "execute/flow_func_thread_pool.h"
#undef private

namespace FlowFunc {
class ThreadPoolSTest : public testing::Test {
protected:
    virtual void SetUp()
    {
        backIsRunOnAiCpu_ = GlobalConfig::Instance().IsRunOnAiCpu();
        GlobalConfig::Instance().SetRunOnAiCpu(false);
    }

    virtual void TearDown()
    {
        GlobalMockObject::verify();
        GlobalConfig::Instance().SetRunOnAiCpu(backIsRunOnAiCpu_);
    }

private:
    bool backIsRunOnAiCpu_ = false;
};

TEST_F(ThreadPoolSTest, init_success)
{
    FlowFuncThreadPool threadPool("udf_thread_");
    std::atomic<uint32_t> count(0);
    auto func = [&count](uint32_t theadIdx) { ++count; };
    int32_t ret = threadPool.Init(func, 2);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    threadPool.WaitForStop();
    EXPECT_EQ(count.load(), 2);
}

TEST_F(ThreadPoolSTest, count_down_latch_test)
{
    FlowFuncThreadPool threadPool("udf_thread_");
    std::atomic<uint32_t> count(0);
    auto func = [&threadPool, &count](uint32_t theadIdx) {
        ++count;
        if (theadIdx % 2 == 0) {
            threadPool.ThreadReady(theadIdx);
        } else {
            threadPool.ThreadAbnormal(theadIdx);
        }
    };
    int32_t ret = threadPool.Init(func, 2);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    threadPool.WaitAllThreadReady();
    threadPool.WaitForStop();
    EXPECT_EQ(count.load(), 2);
}

TEST_F(ThreadPoolSTest, device_init_success)
{
    GlobalConfig::Instance().SetRunOnAiCpu(true);
    MOCKER(system).stubs().will(returnValue(0));
    FlowFuncThreadPool threadPool("udf_thread_");
    std::atomic<uint32_t> count(0);
    auto func = [&count](uint32_t theadIdx) { ++count; };
    int32_t ret = threadPool.Init(func, 2);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    threadPool.WaitForStop();
    EXPECT_EQ(count.load(), 6);
}

TEST_F(ThreadPoolSTest, device_init_failed)
{
    GlobalConfig::Instance().SetRunOnAiCpu(true);
    MOCKER(halGetDeviceInfo).stubs().will(returnValue(DRV_ERROR_NOT_SUPPORT));
    FlowFuncThreadPool threadPool("udf_thread_");
    auto func = [](uint32_t theadIdx) {};
    int32_t ret = threadPool.Init(func, 2);
    EXPECT_NE(ret, FLOW_FUNC_SUCCESS);
    threadPool.WaitForStop();
}

drvError_t halGetDeviceInfoBitmapNotMatch(uint32_t devId, int32_t moduleType, int32_t infoType, int64_t *value)
{
    switch (moduleType) {
        case MODULE_TYPE_AICPU:
            if (infoType == INFO_TYPE_OS_SCHED) {
                *value = 1L;
            } else if (infoType == INFO_TYPE_CORE_NUM) {
                *value = 6L;
            } else if (infoType == INFO_TYPE_OCCUPY) {
                *value = 0b11111000L;
            } else {
                return DRV_ERROR_NOT_SUPPORT;
            }
            break;
        case MODULE_TYPE_CCPU:
        case MODULE_TYPE_DCPU:
            if (infoType == INFO_TYPE_OS_SCHED) {
                *value = 1L;
            } else if (infoType == INFO_TYPE_CORE_NUM) {
                *value = 1L;
            } else {
                return DRV_ERROR_NOT_SUPPORT;
            }
            break;
        default:
            return DRV_ERROR_NOT_SUPPORT;
    }
    return DRV_ERROR_NONE;
}

TEST_F(ThreadPoolSTest, device_aicpu_notmatch)
{
    GlobalConfig::Instance().SetRunOnAiCpu(true);
    MOCKER(halGetDeviceInfo).stubs().will(invoke(halGetDeviceInfoBitmapNotMatch));
    FlowFuncThreadPool threadPool("udf_thread_");
    auto func = [](uint32_t theadIdx) {};
    int32_t ret = threadPool.Init(func, 2);
    EXPECT_NE(ret, FLOW_FUNC_SUCCESS);
    threadPool.WaitForStop();
}

drvError_t halGetDeviceInfoAicpuNotExists(uint32_t devId, int32_t moduleType, int32_t infoType, int64_t *value)
{
    switch (moduleType) {
        case MODULE_TYPE_AICPU:
            if (infoType == INFO_TYPE_OS_SCHED) {
                *value = 0L;
            } else if (infoType == INFO_TYPE_CORE_NUM) {
                *value = 0L;
            } else if (infoType == INFO_TYPE_OCCUPY) {
                *value = 0b11111100L;
            } else {
                return DRV_ERROR_NOT_SUPPORT;
            }
            break;
        case MODULE_TYPE_CCPU:
        case MODULE_TYPE_DCPU:
            if (infoType == INFO_TYPE_OS_SCHED) {
                *value = 1L;
            } else if (infoType == INFO_TYPE_CORE_NUM) {
                *value = 1L;
            } else {
                return DRV_ERROR_NOT_SUPPORT;
            }
            break;
        default:
            return DRV_ERROR_NOT_SUPPORT;
    }
    return DRV_ERROR_NONE;
}

TEST_F(ThreadPoolSTest, device_aicpu_not_exists)
{
    GlobalConfig::Instance().SetRunOnAiCpu(true);
    MOCKER(halGetDeviceInfo).stubs().will(invoke(halGetDeviceInfoAicpuNotExists));
    FlowFuncThreadPool threadPool("udf_thread_");
    auto func = [](uint32_t theadIdx) {};
    int32_t ret = threadPool.Init(func, 2);
    EXPECT_NE(ret, FLOW_FUNC_SUCCESS);
    threadPool.WaitForStop();
}

TEST_F(ThreadPoolSTest, seccomp_stub_test) {
    const scmp_filter_ctx ctx = seccomp_init(SCMP_ACT_ERRNO(1U));
    EXPECT_NE(ctx, nullptr);
    int ret = seccomp_rule_add(ctx, SCMP_ACT_ALLOW, SCMP_SYS(open), 0U);
    EXPECT_EQ(ret, 0);
    ret = seccomp_load(ctx);
    EXPECT_EQ(ret, 0);
}

TEST_F(ThreadPoolSTest, call_system_failed) {
    FlowFuncThreadPool threadPool("udf_thread_");
    MOCKER(system).stubs().will(returnValue(100));
    auto ret = threadPool.WriteTidForAffinity();
    EXPECT_NE(ret, FLOW_FUNC_SUCCESS);
}
}