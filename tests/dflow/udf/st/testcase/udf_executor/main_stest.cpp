/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include "gtest/gtest.h"
#include "mockcpp/mockcpp.hpp"
#include "mmpa/mmpa_api.h"
#include "utils/udf_utils.h"
#define private public
#include "config/global_config.h"
#include "flow_func/flow_func_config_manager.h"
#undef private
#include "dlog_pub.h"

extern int32_t FlowFuncTestMain(int32_t argc, char *argv[]);

namespace FlowFunc {

class MainSTest : public testing::Test {
protected:
    static void TearDownTestCase() {
        // reset device info
        GlobalConfig::Instance().SetPhyDeviceId(-1);
        GlobalConfig::Instance().SetDeviceId(0);
        GlobalConfig::Instance().SetRunOnAiCpu(false);
    }
    virtual void SetUp()
    {
    }

    virtual void TearDown()
    {
        GlobalMockObject::verify();
    }
};

TEST_F(MainSTest, miss_device_id)
{
    char processName[] = "flow_func_executor";
    char paramLoadPathOk[] = "--load_path=./model/batch_model_test.proto";
    char paramGrpNameOk[] = "--group_name=Grp1";
    char paramBaseDir[] = "--base_dir=";
    char paramPhyDeviceId[] = "--phy_device_id=-1";

    char *argv[] = {processName, paramLoadPathOk, paramGrpNameOk, paramBaseDir, paramPhyDeviceId};
    int32_t argc = 5;
    int32_t ret = FlowFuncTestMain(argc, argv);
    EXPECT_NE(ret, 0);
}

TEST_F(MainSTest, device_id_invalid)
{
    char processName[] = "flow_func_executor";
    char paramDeviceIdOk[] = "--device_id=1d";
    char paramLoadPathOk[] = "--load_path=./model/batch_model_test.proto";
    char paramGrpNameOk[] = "--group_name=Grp1";

    char *argv[] = {processName, paramDeviceIdOk, paramLoadPathOk, paramGrpNameOk};
    int32_t argc = 4;
    int32_t ret = FlowFuncTestMain(argc, argv);
    EXPECT_NE(ret, 0);
}

TEST_F(MainSTest, device_id_over_maX)
{
    char processName[] = "flow_func_executor";
    char paramDeviceIdOk[] = "--device_id=65535";
    char paramLoadPathOk[] = "--load_path=./model/batch_model_test.proto";
    char paramGrpNameOk[] = "--group_name=Grp1";

    char *argv[] = {processName, paramDeviceIdOk, paramLoadPathOk, paramGrpNameOk};
    int32_t argc = 4;
    int32_t ret = FlowFuncTestMain(argc, argv);
    EXPECT_NE(ret, 0);
}

TEST_F(MainSTest, miss_load_path)
{
    char processName[] = "flow_func_executor";
    char paramDeviceIdOk[] = "--device_id=1";
    char paramGrpNameOk[] = "--group_name=Grp1";

    char *argv[] = {processName, paramDeviceIdOk, paramGrpNameOk};
    int32_t argc = 3;
    int32_t ret = FlowFuncTestMain(argc, argv);
    EXPECT_NE(ret, 0);
}

TEST_F(MainSTest, miss_group_name)
{
    char processName[] = "flow_func_executor";
    char paramDeviceIdOk[] = "--device_id=1";
    char paramLoadPathOk[] = "--load_path=./model/batch_model_test.proto";

    char *argv[] = {processName, paramDeviceIdOk, paramLoadPathOk};
    int32_t argc = 3;
    int32_t ret = FlowFuncTestMain(argc, argv);
    EXPECT_NE(ret, 0);
}

TEST_F(MainSTest, load_model_failed)
{
    char processName[] = "flow_func_executor";
    char paramDeviceIdOk[] = "--device_id=1";
    char paramLoadPathOk[] = "--load_path=./model/not_exit_batch_model_test.proto";
    char paramGrpNameOk[] = "--group_name=Grp1";

    char *argv[] = {processName, paramDeviceIdOk, paramLoadPathOk, paramGrpNameOk};
    int32_t argc = 4;
    int32_t ret = FlowFuncTestMain(argc, argv);
    EXPECT_NE(ret, 0);
}

TEST_F(MainSTest, phy_device_id_invalid)
{
    char processName[] = "flow_func_executor";
    char paramLoadPathOk[] = "--load_path=./model/batch_model_test.proto";
    char paramGrpNameOk[] = "--group_name=Grp1";
    char paramBaseDir[] = "--base_dir=";
    char paramPhyDeviceId[] = "--phy_device_id=-2";
    char paramDeviceIdOk[] = "--device_id=1";

    char *argv[] = {processName, paramLoadPathOk, paramGrpNameOk, paramBaseDir, paramPhyDeviceId, paramDeviceIdOk};
    int32_t argc = 6;
    int32_t ret = FlowFuncTestMain(argc, argv);
    EXPECT_NE(ret, 0);
}

TEST_F(MainSTest, req_queue_id_invalid)
{
    ::setenv("ASCEND_HOSTPID", "123", 1);
    ::setenv("ASCEND_LOG_SAVE_MODE", "0", 1);
    char processName[] = "flow_func_executor";
    char paraReqQueueIdInvalid[] = "--req_queue_id=a";
    char paramLoadPathOk[] = "--load_path=./model/not_exit_batch_model_test.proto";
    char paramGrpNameOk[] = "--group_name=Grp1";

    bool backIsOnDevice = GlobalConfig::Instance().IsOnDevice();
    GlobalConfig::on_device_ = true;
    char *argv[] = {processName, paraReqQueueIdInvalid, paramLoadPathOk, paramGrpNameOk};
    int32_t argc = 4;
    int32_t ret = FlowFuncTestMain(argc, argv);
    EXPECT_NE(ret, 0);
    ::unsetenv("ASCEND_HOSTPID");
    ::unsetenv("ASCEND_LOG_SAVE_MODE");

    GlobalConfig::on_device_ = backIsOnDevice;
}

TEST_F(MainSTest, rsp_queue_id_invalid)
{
    ::setenv("ASCEND_HOSTPID", "123", 1);
    ::setenv("ASCEND_LOG_SAVE_MODE", "0", 1);
    char processName[] = "flow_func_executor";
    char paraReqQueueIdInvalid[] = "--rsp_queue_id=a";
    char paramLoadPathOk[] = "--load_path=./model/not_exit_batch_model_test.proto";
    char paramGrpNameOk[] = "--group_name=Grp1";

    bool backIsOnDevice = GlobalConfig::Instance().IsOnDevice();
    GlobalConfig::on_device_ = true;
    char *argv[] = {processName, paraReqQueueIdInvalid, paramLoadPathOk, paramGrpNameOk};
    int32_t argc = 4;
    int32_t ret = FlowFuncTestMain(argc, argv);
    EXPECT_NE(ret, 0);
    ::unsetenv("ASCEND_HOSTPID");
    ::unsetenv("ASCEND_LOG_SAVE_MODE");

    GlobalConfig::on_device_ = backIsOnDevice;
}

TEST_F(MainSTest, init_log_success)
{
    ::setenv("ASCEND_HOSTPID", "123", 1);
    ::setenv("ASCEND_LOG_SAVE_MODE", "0", 1);
    char processName[] = "flow_func_executor";
    char paramDeviceIdOk[] = "--device_id=1";
    char paramLoadPathOk[] = "--load_path=./model/not_exit_batch_model_test.proto";
    char paramGrpNameOk[] = "--group_name=Grp1";

    bool backIsOnDevice = GlobalConfig::Instance().IsOnDevice();
    GlobalConfig::on_device_ = true;
    char *argv[] = {processName, paramDeviceIdOk, paramLoadPathOk, paramGrpNameOk};
    int32_t argc = 4;
    int32_t ret = FlowFuncTestMain(argc, argv);
    EXPECT_NE(ret, 0);
    ::unsetenv("ASCEND_HOSTPID");
    ::unsetenv("ASCEND_LOG_SAVE_MODE");

    GlobalConfig::on_device_ = backIsOnDevice;
}

TEST_F(MainSTest, set_flow_func_config_success)
{
    FlowFuncConfigManager::config_ = nullptr;
    EXPECT_FALSE(FlowFuncConfigManager::GetConfig()->GetAbnormalStatus());
    EXPECT_EQ(FlowFuncConfigManager::GetConfig()->GetCurrentSchedThreadIdx(), 0);
    EXPECT_EQ(FlowFuncConfigManager::GetConfig()->GetCurrentSchedGroupId(), 0);
    EXPECT_EQ(FlowFuncConfigManager::GetConfig()->GetFlowMsgQueueSchedGroupId(), 0);
    char processName[] = "flow_func_executor";
    char paramDeviceIdOk[] = "--device_id=1";
    char paramLoadPathOk[] = "--load_path=./model/batch_model_test.proto";
    char paramGrpNameOk[] = "--group_name=Grp1";

    char *argv[] = {processName, paramDeviceIdOk, paramLoadPathOk, paramGrpNameOk};
    int32_t argc = 4;
    int32_t ret = FlowFuncTestMain(argc, argv);
    EXPECT_NE(ret, 0);
    GlobalConfig::Instance().SetAbnormalStatus(true);
    GlobalConfig::Instance().SetCurrentSchedThreadIdx(1);
    GlobalConfig::Instance().SetCurrentSchedGroupId(2);
    GlobalConfig::Instance().SetFlowMsgQueueSchedGroupId(3);
    EXPECT_TRUE(FlowFuncConfigManager::GetConfig()->GetAbnormalStatus());
    EXPECT_EQ(FlowFuncConfigManager::GetConfig()->GetCurrentSchedThreadIdx(), 1);
    EXPECT_EQ(FlowFuncConfigManager::GetConfig()->GetCurrentSchedGroupId(), 2);
    EXPECT_EQ(FlowFuncConfigManager::GetConfig()->GetFlowMsgQueueSchedGroupId(), 3);
}
}