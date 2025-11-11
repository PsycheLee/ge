/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.
 * Description:
 */

#include "gtest/gtest.h"
#include "securec.h"
#include "dlog_pub.h"
#include "inc/external/flow_func/flow_func_defines.h"
#include "toolchain/dump/udf_dump.h"
#include "toolchain/dump/udf_dump_manager.h"
#include "flow_func/mbuf_flow_msg.h"
#include "mockcpp/mockcpp.hpp"
#define private public
#include "config/global_config.h"
#include "toolchain/dump/udf_dump_task_device.h"
#undef private
#include "mmpa/mmpa_api.h"
#include "common/data_utils.h"
#include "ascend_hal.h"

extern int32_t FlowFuncTestMain(int32_t argc, char *argv[]);
namespace FlowFunc {
namespace {
struct MbufImpl {
    uint32_t mbufSize;
    uint8_t reserveHead[256 - sizeof(MbufHeadMsg)];
    MbufHeadMsg headMsg;
    RuntimeTensorDesc tensorDesc;
    uint8_t data[1024];
};


int halMbufAllocExStub(uint64_t size, unsigned int align, unsigned long flag, int grp_id, Mbuf **mbuf)
{
    MbufImpl *mbufImpl = new(std::nothrow)MbufImpl();
    memset_s(mbufImpl, sizeof(MbufImpl), 0, sizeof(MbufImpl));
    mbufImpl->mbufSize = size;
    *mbuf = reinterpret_cast<Mbuf *>(mbufImpl);
    return DRV_ERROR_NONE;
}

int halMbufFreeStub(Mbuf *mbuf)
{
    MbufImpl *mbufImpl = reinterpret_cast<MbufImpl *>(mbuf);
    delete mbufImpl;
    return DRV_ERROR_NONE;
}

int halMbufGetBuffAddrStub(Mbuf *mbuf, void **buf)
{
    MbufImpl *mbufImpl = reinterpret_cast<MbufImpl *>(mbuf);
    *buf = &(mbufImpl->tensorDesc);
    return DRV_ERROR_NONE;
}

int halMbufGetBuffSizeStub(Mbuf *mbuf, uint64_t *totalSize)
{
    MbufImpl *mbufImpl = reinterpret_cast<MbufImpl *>(mbuf);
    *totalSize = mbufImpl->mbufSize;
    return DRV_ERROR_NONE;
}

int halMbufSetDataLenStub(Mbuf *mbuf, uint64_t len)
{
    MbufImpl *mbufImpl = reinterpret_cast<MbufImpl *>(mbuf);
    mbufImpl->mbufSize = len;
    return DRV_ERROR_NONE;
}

int halMbufGetPrivInfoStub(Mbuf *mbuf, void **priv, unsigned int *size)
{
    MbufImpl *mbufImpl = reinterpret_cast<MbufImpl *>(mbuf);
    // start from first byte.
    *priv = &mbufImpl->reserveHead;
    *size = 256;
    return DRV_ERROR_NONE;
}

int halMbufGetDataLenStub(Mbuf *mbuf, uint64_t *len)
{
    MbufImpl *mbufImpl = reinterpret_cast<MbufImpl *>(mbuf);
    *len = mbufImpl->mbufSize;
    return DRV_ERROR_NONE;
}
}
class DumpDeviceUTest : public testing::Test {
protected:
    virtual void SetUp()
    {
        backIsOnDevice_ = GlobalConfig::Instance().IsOnDevice();
        GlobalConfig::on_device_ = true;
        MOCKER(halMbufAllocEx).defaults().will(invoke(halMbufAllocExStub));
        MOCKER(halMbufFree).defaults().will(invoke(halMbufFreeStub));
        MOCKER(halMbufGetBuffAddr).defaults().will(invoke(halMbufGetBuffAddrStub));
        MOCKER(halMbufGetBuffSize).defaults().will(invoke(halMbufGetBuffSizeStub));
        MOCKER(halMbufSetDataLen).defaults().will(invoke(halMbufSetDataLenStub));
        MOCKER(halMbufGetPrivInfo).defaults().will(invoke(halMbufGetPrivInfoStub));
        MOCKER(halMbufGetDataLen).defaults().will(invoke(halMbufGetDataLenStub));
    }

    virtual void TearDown()
    {
        GlobalMockObject::verify();
        GlobalConfig::on_device_ = backIsOnDevice_;
        UdfDumpManager::Instance().ClearDumpInfo();
    }

private:
    bool backIsOnDevice_ = false;
};

TEST_F(DumpDeviceUTest, test_from_main_no_hostpid)
{
    UdfDumpManager::Instance().ClearDumpInfo();
    char processName[] = "flow_func_executor";
    char paramDeviceIdOk[] = "--device_id=1";
    char paramLoadPathOk[] = "--load_path=./model/batch_model_test.proto";
    char paramGrpNameOk[] = "--group_name=Grp1";
    char dumpEnable[] = "ge.exec.enableDump=1";
    char dumpPath[] = "ge.exec.dumpPath=/usr/local";
    char dumpStep[] = "ge.exec.dumpStep=0-5";
    char dumpMode[] = "ge.exec.dumpMode=all";
    char *argv[] = {processName, paramDeviceIdOk, paramLoadPathOk, paramGrpNameOk, dumpEnable, dumpPath, dumpStep, dumpMode};
    int32_t argc = 8;
    int32_t ret = FlowFuncTestMain(argc, argv);
    EXPECT_NE(ret, 0);
    bool enableDump = UdfDumpManager::Instance().IsEnableDump();
    EXPECT_EQ(enableDump, true);
}

TEST_F(DumpDeviceUTest, test_from_main)
{
    UdfDumpManager::Instance().ClearDumpInfo();
    char processName[] = "flow_func_executor";
    char paramDeviceIdOk[] = "--device_id=1";
    char paramLoadPathOk[] = "--load_path=./model/batch_model_test.proto";
    char paramGrpNameOk[] = "--group_name=Grp1";
    char dumpEnable[] = "ge.exec.enableDump=1";
    char dumpPath[] = "ge.exec.dumpPath=/usr/local";
    char dumpStep[] = "ge.exec.dumpStep=0-5";
    char dumpMode[] = "ge.exec.dumpMode=all";
    ::setenv("ASCEND_HOSTPID", "123", 1);
    bool isOnDevice = GlobalConfig::on_device_;
    GlobalConfig::on_device_ = true;
    char *argv[] = {processName, paramDeviceIdOk, paramLoadPathOk, paramGrpNameOk, dumpEnable, dumpPath, dumpStep, dumpMode};
    int32_t argc = 8;
    int32_t ret = FlowFuncTestMain(argc, argv);
    EXPECT_NE(ret, 0);
    bool enableDump = UdfDumpManager::Instance().IsEnableDump();
    EXPECT_EQ(enableDump, true);
    const auto path = UdfDumpManager::Instance().GetDumpPath();
    EXPECT_EQ(path, "/usr/local");
    const auto mode = UdfDumpManager::Instance().GetDumpMode();
    EXPECT_EQ(mode, "all");
    const auto step = UdfDumpManager::Instance().GetDumpStep();
    EXPECT_EQ(step, "0-5");
    const auto pid = UdfDumpManager::Instance().GetHostPid();
    EXPECT_EQ(pid, 123);
    UdfDumpManager::Instance().InitAicpuDump();
    ::unsetenv("ASCEND_HOSTPID");
    GlobalConfig::on_device_ = isOnDevice;
}

TEST_F(DumpDeviceUTest, dump_output_with_dump_input)
{
    UdfDumpManager::Instance().EnableDump();
    UdfDumpManager::Instance().SetDumpMode("input");
    UdfDumpManager::Instance().ClearDumpInfo();
    MbufTensor * inputFlowTensor;
    std::string flowFuncInfo ="test_func1";
    int32_t ret = UdfDump::DumpOutput(flowFuncInfo, 0, inputFlowTensor, 0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
}

TEST_F(DumpDeviceUTest, dump_input_success)
{
    std::vector<MbufTensor *> inputFlowTensors;
    std::vector<int64_t> shape = {1, 2, 3};
    TensorDataType dataType = TensorDataType::DT_INT32;
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, {});
    uint64_t expectDataSize = CalcDataSize(shape, dataType);
    uint64_t expectElementCnt = CalcElementCnt(shape);
    EXPECT_NE(mbufFlowMsg, nullptr);
    auto mbufTensor = mbufFlowMsg->GetTensor();
    EXPECT_NE(mbufTensor, nullptr);
    inputFlowTensors.emplace_back(dynamic_cast<MbufTensor *>(mbufTensor));
    const std::string flowFuncInfo ="test_func1";
    UdfDumpTaskDevice udfDumpTaskPtr(flowFuncInfo, 1, 1);
    auto ret = udfDumpTaskPtr.PreProcessInput(inputFlowTensors);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    EXPECT_EQ(udfDumpTaskPtr.base_dump_data_.input_size(), 1);
    ret = udfDumpTaskPtr.DumpOpInfo("/var/log/", 0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
}

TEST_F(DumpDeviceUTest, dump_input_with_null_tensor_success)
{
    std::vector<MbufTensor *> inputFlowTensors(2);
    std::vector<int64_t> shape = {1, 2, 3};
    TensorDataType dataType = TensorDataType::DT_INT32;
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, {});
    uint64_t expectDataSize = CalcDataSize(shape, dataType);
    uint64_t expectElementCnt = CalcElementCnt(shape);
    EXPECT_NE(mbufFlowMsg, nullptr);
    auto mbufTensor = mbufFlowMsg->GetTensor();
    EXPECT_NE(mbufTensor, nullptr);
    inputFlowTensors[0] = nullptr;
    inputFlowTensors[1] = dynamic_cast<MbufTensor *>(mbufTensor);
    const std::string flowFuncInfo ="test_func1";
    UdfDumpTaskDevice udfDumpTaskPtr(flowFuncInfo, 1, 1);
    auto ret = udfDumpTaskPtr.PreProcessInput(inputFlowTensors);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    EXPECT_EQ(udfDumpTaskPtr.base_dump_data_.input_size(), 2);
    auto &input = udfDumpTaskPtr.base_dump_data_.input(0);
    EXPECT_EQ(input.size(), 0);
    ret = udfDumpTaskPtr.DumpOpInfo("/var/log/", 0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
}

TEST_F(DumpDeviceUTest, dump_output_success)
{
    std::vector<int64_t> shape = {1, 2, 3};
    TensorDataType dataType = TensorDataType::DT_INT32;
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, {});
    uint64_t expectDataSize = CalcDataSize(shape, dataType);
    uint64_t expectElementCnt = CalcElementCnt(shape);
    auto mbufTensor = dynamic_cast<MbufTensor *>(mbufFlowMsg->GetTensor());
    const std::string flowFuncInfo ="test_func1";
    UdfDumpTaskDevice udfDumpTaskPtr(flowFuncInfo, 1, 1);
    auto ret = udfDumpTaskPtr.PreProcessOutput(0, mbufTensor);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    EXPECT_EQ(udfDumpTaskPtr.base_dump_data_.output_size(), 1);
    ret = udfDumpTaskPtr.DumpOpInfo("/var/log/", 0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
}

TEST_F(DumpDeviceUTest, dump_output_with_index_1_success)
{
    std::vector<int64_t> shape = {1, 2, 3};
    TensorDataType dataType = TensorDataType::DT_INT32;
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, {});
    uint64_t expectDataSize = CalcDataSize(shape, dataType);
    uint64_t expectElementCnt = CalcElementCnt(shape);
    auto mbufTensor = dynamic_cast<MbufTensor *>(mbufFlowMsg->GetTensor());
    const std::string flowFuncInfo ="test_func1";
    UdfDumpTaskDevice udfDumpTaskPtr(flowFuncInfo, 1, 1);
    auto ret = udfDumpTaskPtr.PreProcessOutput(1, mbufTensor);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    EXPECT_EQ(udfDumpTaskPtr.base_dump_data_.output_size(), 2);
    auto &output = udfDumpTaskPtr.base_dump_data_.output(0);
    EXPECT_EQ(output.size(), 0);
}
}