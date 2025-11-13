/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include "gtest/gtest.h"
#include "dlog_pub.h"
#include "flow_func/logger/flow_func_logger_flow_control.h"

namespace FlowFunc {
class FlowFuncLoggerFlowControlUTest : public testing::Test {
protected:
    static constexpr int32_t MODULE_ID_UDF_RUN_LOG = RUN_LOG_MASK | static_cast<int32_t>(UDF);
    static constexpr int32_t MODULE_ID_UDF_DEBUG_LOG = DEBUG_LOG_MASK | static_cast<int32_t>(UDF);

    virtual void SetUp()
    {
        backupRunLogLevel_ = dlog_getlevel(MODULE_ID_UDF_RUN_LOG, &backupEnableEvent_);
        backupDebugLogLevel_ = dlog_getlevel(MODULE_ID_UDF_DEBUG_LOG, &backupEnableEvent_);
    }

    virtual void TearDown()
    {
        dlog_setlevel(MODULE_ID_UDF_RUN_LOG, backupRunLogLevel_, backupEnableEvent_);
        dlog_setlevel(MODULE_ID_UDF_DEBUG_LOG, backupDebugLogLevel_, backupEnableEvent_);
    }

private:
    int32_t backupEnableEvent_ = 1;
    int32_t backupDebugLogLevel_ = DLOG_ERROR;
    int32_t backupRunLogLevel_ = DLOG_ERROR;
};

// debug log level no flow control
TEST_F(FlowFuncLoggerFlowControlUTest, debug_log_debug_level_test)
{
    FlowFuncLoggerFlowControl flowControl(FlowFuncLogType::DEBUG_LOG);
    dlog_setlevel(MODULE_ID_UDF_DEBUG_LOG, DLOG_DEBUG, 1);
    flowControl.RefreshLimitNum();
    for (int i = 0; i < 1000; ++i) {
        EXPECT_TRUE(flowControl.TryAcquire());
    }
}

// info log level: limit 100/s, transient limit 1000.
TEST_F(FlowFuncLoggerFlowControlUTest, debug_log_info_level_test)
{
    FlowFuncLoggerFlowControl flowControl(FlowFuncLogType::DEBUG_LOG);
    dlog_setlevel(MODULE_ID_UDF_DEBUG_LOG, DLOG_INFO, 1);
    // first limit set to max value.
    flowControl.RefreshLimitNum();
    for (int i = 0; i < 1000; ++i) {
        EXPECT_TRUE(flowControl.TryAcquire());
    }
    EXPECT_FALSE(flowControl.TryAcquire());

    flowControl.RefreshLimitNum();
    for (int i = 0; i < 100; ++i) {
        EXPECT_TRUE(flowControl.TryAcquire());
    }
    EXPECT_FALSE(flowControl.TryAcquire());

    // refresh 2 times, limit num is 200;
    flowControl.RefreshLimitNum();
    flowControl.RefreshLimitNum();
    for (int i = 0; i < 200; ++i) {
        EXPECT_TRUE(flowControl.TryAcquire());
    }
    EXPECT_FALSE(flowControl.TryAcquire());

    // refresh 10 times, limit num is 1000;
    for (int i = 0; i < 10; ++i) {
        flowControl.RefreshLimitNum();
    }
    for (int i = 0; i < 1000; ++i) {
        EXPECT_TRUE(flowControl.TryAcquire());
    }
    EXPECT_FALSE(flowControl.TryAcquire());

    // refresh over 10 times, limit num is also 1000;
    for (int i = 0; i < 15; ++i) {
        flowControl.RefreshLimitNum();
    }
    for (int i = 0; i < 1000; ++i) {
        EXPECT_TRUE(flowControl.TryAcquire());
    }
    EXPECT_FALSE(flowControl.TryAcquire());
}

// warn log limit 50/s, transient limit 400.
TEST_F(FlowFuncLoggerFlowControlUTest, debug_log_warn_level_test)
{
    FlowFuncLoggerFlowControl flowControl(FlowFuncLogType::DEBUG_LOG);
    dlog_setlevel(MODULE_ID_UDF_DEBUG_LOG, DLOG_WARN, 1);
    constexpr int32_t addLimitNumPerTime = 50;
    // first limit set to max value.
    flowControl.RefreshLimitNum();
    for (int i = 0; i < 400; ++i) {
        EXPECT_TRUE(flowControl.TryAcquire());
    }
    EXPECT_FALSE(flowControl.TryAcquire());

    flowControl.RefreshLimitNum();
    for (int i = 0; i < addLimitNumPerTime; ++i) {
        EXPECT_TRUE(flowControl.TryAcquire());
    }
    EXPECT_FALSE(flowControl.TryAcquire());

    // refresh 2 times, limit num is 50 * 2;
    flowControl.RefreshLimitNum();
    flowControl.RefreshLimitNum();
    for (int i = 0; i < addLimitNumPerTime * 2; ++i) {
        EXPECT_TRUE(flowControl.TryAcquire());
    }
    EXPECT_FALSE(flowControl.TryAcquire());

    // refresh 8 times, limit num is 8 * 50;
    for (int i = 0; i < 8; ++i) {
        flowControl.RefreshLimitNum();
    }
    for (int i = 0; i < 8 * addLimitNumPerTime; ++i) {
        EXPECT_TRUE(flowControl.TryAcquire());
    }
    EXPECT_FALSE(flowControl.TryAcquire());

    // refresh over 8 times, limit num is also 400;
    for (int i = 0; i < 10; ++i) {
        flowControl.RefreshLimitNum();
    }
    for (int i = 0; i < 8 * addLimitNumPerTime; ++i) {
        EXPECT_TRUE(flowControl.TryAcquire());
    }
    EXPECT_FALSE(flowControl.TryAcquire());
}

// error log limit 50/s, transient limit 400.
TEST_F(FlowFuncLoggerFlowControlUTest, debug_log_error_level_test)
{
    FlowFuncLoggerFlowControl flowControl(FlowFuncLogType::DEBUG_LOG);
    dlog_setlevel(MODULE_ID_UDF_DEBUG_LOG, DLOG_ERROR, 1);
    constexpr int32_t addLimitNumPerTime = 50;
    // first limit set to max value.
    flowControl.RefreshLimitNum();
    for (int i = 0; i < 400; ++i) {
        EXPECT_TRUE(flowControl.TryAcquire());
    }
    EXPECT_FALSE(flowControl.TryAcquire());

    flowControl.RefreshLimitNum();
    for (int i = 0; i < addLimitNumPerTime; ++i) {
        EXPECT_TRUE(flowControl.TryAcquire());
    }
    EXPECT_FALSE(flowControl.TryAcquire());

    // refresh 2 times, limit num is 50 * 2;
    flowControl.RefreshLimitNum();
    flowControl.RefreshLimitNum();
    for (int i = 0; i < addLimitNumPerTime * 2; ++i) {
        EXPECT_TRUE(flowControl.TryAcquire());
    }
    EXPECT_FALSE(flowControl.TryAcquire());

    // refresh 8 times, limit num is 8 * 50;
    for (int i = 0; i < 8; ++i) {
        flowControl.RefreshLimitNum();
    }
    for (int i = 0; i < 8 * addLimitNumPerTime; ++i) {
        EXPECT_TRUE(flowControl.TryAcquire());
    }
    EXPECT_FALSE(flowControl.TryAcquire());

    // refresh over 8 times, limit num is also 400;
    for (int i = 0; i < 10; ++i) {
        flowControl.RefreshLimitNum();
    }
    for (int i = 0; i < 8 * addLimitNumPerTime; ++i) {
        EXPECT_TRUE(flowControl.TryAcquire());
    }
    EXPECT_FALSE(flowControl.TryAcquire());
}

//  run log limit 50/s, transient limit 400.
TEST_F(FlowFuncLoggerFlowControlUTest, run_log_error_level_test)
{
    FlowFuncLoggerFlowControl flowControl(FlowFuncLogType::RUN_LOG);
    dlog_setlevel(MODULE_ID_UDF_DEBUG_LOG, DLOG_ERROR, 1);
    constexpr int32_t addLimitNumPerTime = 50;
    // first limit set to max value.
    flowControl.RefreshLimitNum();
    for (int i = 0; i < 400; ++i) {
        EXPECT_TRUE(flowControl.TryAcquire());
    }
    EXPECT_FALSE(flowControl.TryAcquire());

    flowControl.RefreshLimitNum();
    for (int i = 0; i < addLimitNumPerTime; ++i) {
        EXPECT_TRUE(flowControl.TryAcquire());
    }
    EXPECT_FALSE(flowControl.TryAcquire());

    // refresh 2 times, limit num is 50 * 2;
    flowControl.RefreshLimitNum();
    flowControl.RefreshLimitNum();
    for (int i = 0; i < addLimitNumPerTime * 2; ++i) {
        EXPECT_TRUE(flowControl.TryAcquire());
    }
    EXPECT_FALSE(flowControl.TryAcquire());

    // refresh 8 times, limit num is 8 * 50;
    for (int i = 0; i < 8; ++i) {
        flowControl.RefreshLimitNum();
    }
    for (int i = 0; i < 8 * addLimitNumPerTime; ++i) {
        EXPECT_TRUE(flowControl.TryAcquire());
    }
    EXPECT_FALSE(flowControl.TryAcquire());

    // refresh over 8 times, limit num is also 400;
    for (int i = 0; i < 10; ++i) {
        flowControl.RefreshLimitNum();
    }
    for (int i = 0; i < 8 * addLimitNumPerTime; ++i) {
        EXPECT_TRUE(flowControl.TryAcquire());
    }
    EXPECT_FALSE(flowControl.TryAcquire());
}
}