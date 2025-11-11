/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include "gtest/gtest.h"
#include "mockcpp/mockcpp.hpp"
#include "mmpa/mmpa_api.h"
#define private public
#include "config/global_config.h"
#undef private
#include "dlog_pub.h"

extern int32_t FlowFuncTestMain(int32_t argc, char *argv[]);

namespace FlowFunc {

class MainUTest : public testing::Test {
protected:
    static void TearDownTestCase() {
        // reset device info
        GlobalConfig::Instance().SetPhyDeviceId(-1);
        GlobalConfig::Instance().SetDeviceId(0);
    }
    virtual void SetUp()
    {
        backIsOnDevice_ = GlobalConfig::Instance().IsOnDevice();
    }

    virtual void TearDown()
    {
        GlobalMockObject::verify();
        GlobalConfig::on_device_ = backIsOnDevice_;
    }

private:
    bool backIsOnDevice_ = false;
};

int DlogSetAttrStub(LogAttr logAttr){
    return -1;
}

TEST_F(MainUTest, miss_device_id)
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

TEST_F(MainUTest, device_id_invalid)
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

TEST_F(MainUTest, device_id_over_maX)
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

TEST_F(MainUTest, miss_load_path)
{
    char processName[] = "flow_func_executor";
    char paramDeviceIdOk[] = "--device_id=1";
    char paramGrpNameOk[] = "--group_name=Grp1";

    char *argv[] = {processName, paramDeviceIdOk, paramGrpNameOk};
    int32_t argc = 3;
    int32_t ret = FlowFuncTestMain(argc, argv);
    EXPECT_NE(ret, 0);
}

TEST_F(MainUTest, miss_group_name)
{
    char processName[] = "flow_func_executor";
    char paramDeviceIdOk[] = "--device_id=1";
    char paramLoadPathOk[] = "--load_path=./model/batch_model_test.proto";

    char *argv[] = {processName, paramDeviceIdOk, paramLoadPathOk};
    int32_t argc = 3;
    int32_t ret = FlowFuncTestMain(argc, argv);
    EXPECT_NE(ret, 0);
}

TEST_F(MainUTest, load_model_failed)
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

TEST_F(MainUTest, phy_device_id_invalid)
{
    char processName[] = "flow_func_executor";
    char paramLoadPathOk[] = "--load_path=./model/batch_model_test.proto";
    char paramGrpNameOk[] = "--group_name=Grp1";
    char paramBaseDir[] = "--base_dir=";
    char paramPhyDeviceIdLessThanMin[] = "--phy_device_id=-2";
    char paramDeviceIdOk[] = "--device_id=1";

    char *argv[] = {
        processName, paramLoadPathOk, paramGrpNameOk, paramBaseDir, paramPhyDeviceIdLessThanMin, paramDeviceIdOk};
    int32_t argc = 6;
    int32_t ret = FlowFuncTestMain(argc, argv);
    EXPECT_NE(ret, 0);
    char paramPhyDeviceIdInvalid[] = "--phy_device_id=1d";
    char *argv1[] = {
        processName, paramLoadPathOk, paramGrpNameOk, paramBaseDir, paramPhyDeviceIdInvalid, paramDeviceIdOk};
    ret = FlowFuncTestMain(argc, argv1);
    EXPECT_NE(ret, 0);
}
TEST_F(MainUTest, init_log_error)
{
    ::setenv("ASCEND_HOSTPID", "123", 1);
    ::setenv("ASCEND_LOG_SAVE_MODE", "0", 1);
    char processName[] = "flow_func_executor";
    char paramDeviceIdOk[] = "--device_id=1";
    char paramLoadPathOk[] = "--load_path=./model/not_exit_batch_model_test.proto";
    char paramGrpNameOk[] = "--group_name=Grp1";

    MOCKER(DlogSetAttr).defaults().will(invoke(DlogSetAttrStub));
    char *argv[] = {processName, paramDeviceIdOk, paramLoadPathOk, paramGrpNameOk};
    int32_t argc = 4;
    int32_t ret = FlowFuncTestMain(argc, argv);
    EXPECT_NE(ret, 0);
    GlobalConfig::on_device_ = true;
    ret = FlowFuncTestMain(argc, argv);
    EXPECT_NE(ret, 0);
    ::unsetenv("ASCEND_HOSTPID");
    ::unsetenv("ASCEND_LOG_SAVE_MODE");
}

TEST_F(MainUTest, npu_sched_invalid)
{
    char processName[] = "flow_func_executor";
    char paramDeviceIdOk[] = "--device_id=1";
    char paramLoadPathOk[] = "--load_path=./model/batch_model_test.proto";
    char paramGrpNameInvalid0[] = "--npu_sched=Grp1";
    char paramGrpNameInvalid1[] = "--npu_sched=2";

    char *argv[] = {processName, paramDeviceIdOk, paramLoadPathOk, paramGrpNameInvalid0};
    int32_t argc = 4;
    int32_t ret = FlowFuncTestMain(argc, argv);
    EXPECT_NE(ret, 0);

    char *argv1[] = {processName, paramDeviceIdOk, paramLoadPathOk, paramGrpNameInvalid1};
    int32_t argc1 = 4;
    int32_t ret1 = FlowFuncTestMain(argc1, argv1);
    EXPECT_NE(ret1, 0);
}
}