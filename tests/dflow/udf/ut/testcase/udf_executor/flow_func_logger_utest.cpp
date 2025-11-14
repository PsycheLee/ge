/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include "gtest/gtest.h"
#include "dlog_pub.h"
#include "flow_func/logger/flow_func_logger_impl.h"
#include "flow_func/logger/flow_func_logger_manager.h"

namespace FlowFunc {
class FlowFuncLoggerUTest : public testing::Test {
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

TEST_F(FlowFuncLoggerUTest, debug_log_test)
{
    FlowFuncLoggerImpl logger(FlowFuncLogType::DEBUG_LOG);
    dlog_setlevel(UDF, DLOG_NULL, 1);
    logger.Debug("test debug");
    EXPECT_TRUE(logger.StatisticInfo().find("log_d:0") != std::string::npos);

    dlog_setlevel(UDF, DLOG_ERROR, 1);
    logger.Debug("test debug");
    EXPECT_TRUE(logger.StatisticInfo().find("log_d:0") != std::string::npos);

    dlog_setlevel(UDF, DLOG_WARN, 1);
    logger.Debug("test debug");
    EXPECT_TRUE(logger.StatisticInfo().find("log_d:0") != std::string::npos);

    dlog_setlevel(UDF, DLOG_INFO, 1);
    logger.Debug("test debug");
    EXPECT_TRUE(logger.StatisticInfo().find("log_d:0") != std::string::npos);

    dlog_setlevel(UDF, DLOG_DEBUG, 1);
    logger.Debug("test debug");
    EXPECT_TRUE(logger.StatisticInfo().find("log_d:1") != std::string::npos);
}

TEST_F(FlowFuncLoggerUTest, info_log_test)
{
    FlowFuncLoggerImpl logger(FlowFuncLogType::DEBUG_LOG);
    dlog_setlevel(UDF, DLOG_NULL, 1);
    logger.Info("test info");
    EXPECT_TRUE(logger.StatisticInfo().find("log_i:0") != std::string::npos);

    dlog_setlevel(UDF, DLOG_ERROR, 1);
    logger.Info("test info");
    EXPECT_TRUE(logger.StatisticInfo().find("log_i:0") != std::string::npos);

    dlog_setlevel(UDF, DLOG_WARN, 1);
    logger.Info("test info");
    EXPECT_TRUE(logger.StatisticInfo().find("log_i:0") != std::string::npos);

    dlog_setlevel(UDF, DLOG_INFO, 1);
    logger.Info("test info");
    EXPECT_TRUE(logger.StatisticInfo().find("log_i:1") != std::string::npos);

    dlog_setlevel(UDF, DLOG_DEBUG, 1);
    logger.Info("test info");
    EXPECT_TRUE(logger.StatisticInfo().find("log_i:2") != std::string::npos);
}

TEST_F(FlowFuncLoggerUTest, warn_log_test)
{
    FlowFuncLoggerImpl logger(FlowFuncLogType::DEBUG_LOG);
    dlog_setlevel(UDF, DLOG_NULL, 1);
    logger.Warn("test warn");
    EXPECT_TRUE(logger.StatisticInfo().find("log_w:0") != std::string::npos);

    dlog_setlevel(UDF, DLOG_ERROR, 1);
    logger.Warn("test warn");
    EXPECT_TRUE(logger.StatisticInfo().find("log_w:0") != std::string::npos);

    dlog_setlevel(UDF, DLOG_WARN, 1);
    logger.Warn("test warn");
    EXPECT_TRUE(logger.StatisticInfo().find("log_w:1") != std::string::npos);

    dlog_setlevel(UDF, DLOG_INFO, 1);
    logger.Warn("test warn");
    EXPECT_TRUE(logger.StatisticInfo().find("log_w:2") != std::string::npos);

    dlog_setlevel(UDF, DLOG_DEBUG, 1);
    logger.Warn("test warn");
    EXPECT_TRUE(logger.StatisticInfo().find("log_w:3") != std::string::npos);
}

TEST_F(FlowFuncLoggerUTest, error_log_test)
{
    FlowFuncLoggerImpl logger(FlowFuncLogType::DEBUG_LOG);
    dlog_setlevel(UDF, DLOG_NULL, 1);
    logger.Error("test error");
    EXPECT_TRUE(logger.StatisticInfo().find("log_e:0") != std::string::npos);

    dlog_setlevel(UDF, DLOG_ERROR, 1);
    logger.Error("test error");
    EXPECT_TRUE(logger.StatisticInfo().find("log_e:1") != std::string::npos);

    dlog_setlevel(UDF, DLOG_WARN, 1);
    logger.Error("test error");
    EXPECT_TRUE(logger.StatisticInfo().find("log_e:2") != std::string::npos);

    dlog_setlevel(UDF, DLOG_INFO, 1);
    logger.Error("test error");
    EXPECT_TRUE(logger.StatisticInfo().find("log_e:3") != std::string::npos);

    dlog_setlevel(UDF, DLOG_DEBUG, 1);
    logger.Error("test error");
    EXPECT_TRUE(logger.StatisticInfo().find("log_e:4") != std::string::npos);
}

TEST_F(FlowFuncLoggerUTest, check_debug_log_enable)
{
    FlowFuncLoggerImpl logger(FlowFuncLogType::DEBUG_LOG);
    dlog_setlevel(UDF, DLOG_NULL, 1);
    EXPECT_FALSE(logger.IsLogEnable(FlowFuncLogLevel::DEBUG));
    EXPECT_FALSE(logger.IsLogEnable(FlowFuncLogLevel::INFO));
    EXPECT_FALSE(logger.IsLogEnable(FlowFuncLogLevel::WARN));
    EXPECT_FALSE(logger.IsLogEnable(FlowFuncLogLevel::ERROR));

    dlog_setlevel(UDF, DLOG_ERROR, 1);
    EXPECT_FALSE(logger.IsLogEnable(FlowFuncLogLevel::DEBUG));
    EXPECT_FALSE(logger.IsLogEnable(FlowFuncLogLevel::INFO));
    EXPECT_FALSE(logger.IsLogEnable(FlowFuncLogLevel::WARN));
    EXPECT_TRUE(logger.IsLogEnable(FlowFuncLogLevel::ERROR));

    dlog_setlevel(UDF, DLOG_WARN, 1);
    EXPECT_FALSE(logger.IsLogEnable(FlowFuncLogLevel::DEBUG));
    EXPECT_FALSE(logger.IsLogEnable(FlowFuncLogLevel::INFO));
    EXPECT_TRUE(logger.IsLogEnable(FlowFuncLogLevel::WARN));
    EXPECT_TRUE(logger.IsLogEnable(FlowFuncLogLevel::ERROR));

    dlog_setlevel(UDF, DLOG_INFO, 1);
    EXPECT_FALSE(logger.IsLogEnable(FlowFuncLogLevel::DEBUG));
    EXPECT_TRUE(logger.IsLogEnable(FlowFuncLogLevel::INFO));
    EXPECT_TRUE(logger.IsLogEnable(FlowFuncLogLevel::WARN));
    EXPECT_TRUE(logger.IsLogEnable(FlowFuncLogLevel::ERROR));

    dlog_setlevel(UDF, DLOG_DEBUG, 1);
    EXPECT_TRUE(logger.IsLogEnable(FlowFuncLogLevel::DEBUG));
    EXPECT_TRUE(logger.IsLogEnable(FlowFuncLogLevel::INFO));
    EXPECT_TRUE(logger.IsLogEnable(FlowFuncLogLevel::WARN));
    EXPECT_TRUE(logger.IsLogEnable(FlowFuncLogLevel::ERROR));
}

TEST_F(FlowFuncLoggerUTest, check_run_log_enable)
{
    FlowFuncLoggerImpl logger(FlowFuncLogType::RUN_LOG);
    dlog_setlevel(MODULE_ID_UDF_RUN_LOG, DLOG_NULL, 1);
    EXPECT_FALSE(logger.IsLogEnable(FlowFuncLogLevel::DEBUG));
    EXPECT_FALSE(logger.IsLogEnable(FlowFuncLogLevel::INFO));
    EXPECT_FALSE(logger.IsLogEnable(FlowFuncLogLevel::WARN));
    EXPECT_FALSE(logger.IsLogEnable(FlowFuncLogLevel::ERROR));

    dlog_setlevel(MODULE_ID_UDF_RUN_LOG, DLOG_ERROR, 1);
    EXPECT_FALSE(logger.IsLogEnable(FlowFuncLogLevel::DEBUG));
    EXPECT_FALSE(logger.IsLogEnable(FlowFuncLogLevel::INFO));
    EXPECT_FALSE(logger.IsLogEnable(FlowFuncLogLevel::WARN));
    EXPECT_TRUE(logger.IsLogEnable(FlowFuncLogLevel::ERROR));

    dlog_setlevel(MODULE_ID_UDF_RUN_LOG, DLOG_WARN, 1);
    EXPECT_FALSE(logger.IsLogEnable(FlowFuncLogLevel::DEBUG));
    EXPECT_FALSE(logger.IsLogEnable(FlowFuncLogLevel::INFO));
    EXPECT_TRUE(logger.IsLogEnable(FlowFuncLogLevel::WARN));
    EXPECT_TRUE(logger.IsLogEnable(FlowFuncLogLevel::ERROR));

    dlog_setlevel(MODULE_ID_UDF_RUN_LOG, DLOG_INFO, 1);
    EXPECT_FALSE(logger.IsLogEnable(FlowFuncLogLevel::DEBUG));
    EXPECT_TRUE(logger.IsLogEnable(FlowFuncLogLevel::INFO));
    EXPECT_TRUE(logger.IsLogEnable(FlowFuncLogLevel::WARN));
    EXPECT_TRUE(logger.IsLogEnable(FlowFuncLogLevel::ERROR));

    dlog_setlevel(MODULE_ID_UDF_RUN_LOG, DLOG_DEBUG, 1);
    EXPECT_TRUE(logger.IsLogEnable(FlowFuncLogLevel::DEBUG));
    EXPECT_TRUE(logger.IsLogEnable(FlowFuncLogLevel::INFO));
    EXPECT_TRUE(logger.IsLogEnable(FlowFuncLogLevel::WARN));
    EXPECT_TRUE(logger.IsLogEnable(FlowFuncLogLevel::ERROR));
}

TEST_F(FlowFuncLoggerUTest, debug_log_flow_control)
{
    FlowFuncLoggerImpl logger(FlowFuncLogType::DEBUG_LOG);
    dlog_setlevel(UDF, DLOG_INFO, 1);
    // first set control 1000
    logger.RefreshLimitNum();

    for (int32_t i = 0; i < 1000; ++i) {
        logger.Info("test info log");
    }
    logger.Error("test error");
    logger.Warn("test warn");
    logger.Warn("test warn");
    logger.Info("test info");
    logger.Info("test info");
    logger.Info("test info");
    logger.Debug("test debug");
    logger.Debug("test debug");
    logger.Debug("test debug");
    logger.Debug("test debug");
    auto statisticInfo = logger.StatisticInfo();
    // control static
    EXPECT_TRUE(statisticInfo.find("[log_e:1, log_w:2, log_i:3, log_d:0]") != std::string::npos)
                    << ", but statisticInfo=" << statisticInfo;
    // write static
    EXPECT_TRUE(statisticInfo.find("[log_e:0, log_w:0, log_i:1000, log_d:0]") != std::string::npos)
                    << ", but statisticInfo=" << statisticInfo;

    // add control 100
    logger.RefreshLimitNum();
    for (int32_t i = 0; i < 100; ++i) {
        logger.Info("test info log");
    }
    logger.Error("test error");
    logger.Warn("test warn");
    logger.Info("test info");
    logger.Debug("test debug");
    logger.Debug("test debug");
    statisticInfo = logger.StatisticInfo();
    // control static
    EXPECT_TRUE(statisticInfo.find("[log_e:2, log_w:3, log_i:4, log_d:0]") != std::string::npos)
                    << ", but statisticInfo=" << statisticInfo;
    // write static
    EXPECT_TRUE(statisticInfo.find("[log_e:0, log_w:0, log_i:1100, log_d:0]") != std::string::npos)
                    << ", but statisticInfo=" << statisticInfo;
}

TEST_F(FlowFuncLoggerUTest, run_log_flow_control)
{
    FlowFuncLoggerImpl logger(FlowFuncLogType::RUN_LOG);
    dlog_setlevel(MODULE_ID_UDF_RUN_LOG, DLOG_DEBUG, 1);
    // first set control 400
    logger.RefreshLimitNum();

    for (int32_t i = 0; i < 400; ++i) {
        logger.Debug("test debug log");
    }
    logger.Error("test error");
    logger.Warn("test warn");
    logger.Warn("test warn");
    logger.Info("test info");
    logger.Info("test info");
    logger.Info("test info");
    logger.Debug("test debug");
    logger.Debug("test debug");
    logger.Debug("test debug");
    logger.Debug("test debug");
    auto statisticInfo = logger.StatisticInfo();
    // control static
    EXPECT_TRUE(statisticInfo.find("[log_e:1, log_w:2, log_i:3, log_d:4]") != std::string::npos)
                    << ", but statisticInfo=" << statisticInfo;
    // write static
    EXPECT_TRUE(statisticInfo.find("[log_e:0, log_w:0, log_i:0, log_d:400]") != std::string::npos)
                    << ", but statisticInfo=" << statisticInfo;

    // add control 50
    logger.RefreshLimitNum();
    for (int32_t i = 0; i < 50; ++i) {
        logger.Debug("test debug log");
    }
    logger.Error("test error");
    logger.Warn("test warn");
    logger.Info("test info");
    logger.Debug("test debug");
    statisticInfo = logger.StatisticInfo();
    // control static
    EXPECT_TRUE(statisticInfo.find("[log_e:2, log_w:3, log_i:4, log_d:5]") != std::string::npos)
                    << ", but statisticInfo=" << statisticInfo;
    // write static
    EXPECT_TRUE(statisticInfo.find("[log_e:0, log_w:0, log_i:0, log_d:450]") != std::string::npos)
                    << ", but statisticInfo=" << statisticInfo;
}

TEST_F(FlowFuncLoggerUTest, get_logger_test)
{
    auto &debugLogger1 = FlowFuncLoggerManager::Instance().GetLogger(FlowFuncLogType::DEBUG_LOG);
    auto &debugLogger2 = FlowFuncLoggerManager::Instance().GetLogger(FlowFuncLogType::DEBUG_LOG);
    auto &runLogger1 = FlowFuncLoggerManager::Instance().GetLogger(FlowFuncLogType::RUN_LOG);
    auto &runLogger2 = FlowFuncLoggerManager::Instance().GetLogger(FlowFuncLogType::RUN_LOG);
    EXPECT_EQ(&debugLogger1, &debugLogger2);
    EXPECT_EQ(&runLogger1, &runLogger2);
    EXPECT_NE(&debugLogger1, &runLogger1);
}
}