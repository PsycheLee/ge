/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include "gtest/gtest.h"
#include "securec.h"
#include "utils/udf_test_helper.h"
#include "ascend_hal.h"
#include "mockcpp/mockcpp.hpp"
#include "common/data_utils.h"
#include "flow_func/mbuf_flow_msg.h"
#define private public
#include "config/global_config.h"
#include "execute/flow_model_impl.h"
#undef private

namespace FlowFunc {
namespace {

struct MbufImpl {
    uint32_t mbufSize;
    uint8_t reserveHead[256];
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

int halMbufCopyRefStub(Mbuf *mbuf, Mbuf **newMbuf)
{
    MbufImpl *srcMbufImpl = reinterpret_cast<MbufImpl *>(mbuf);
    MbufImpl *newMbufImpl = new(std::nothrow)MbufImpl();
    memcpy_s(newMbufImpl, sizeof(MbufImpl), srcMbufImpl, sizeof(MbufImpl));
    *newMbuf = reinterpret_cast<Mbuf *>(newMbufImpl);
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

drvError_t halQueueDeQueueStub(unsigned int devId, unsigned int qid, void **mbuf)
{
    Mbuf *buf = nullptr;
    (void)halMbufAllocExStub(sizeof(RuntimeTensorDesc) + 1024, 0, 0, 0, &buf);
    *mbuf = buf;
    void *dataBuf = nullptr;
    halMbufGetBuffAddrStub(buf, &dataBuf);
    auto tensorDesc = static_cast<RuntimeTensorDesc *>(dataBuf);
    tensorDesc->dtype = static_cast<int64_t>(TensorDataType::DT_INT8);
    tensorDesc->shape[0] = 1;
    tensorDesc->shape[1] = 1024;
    return DRV_ERROR_NONE;
}

drvError_t halQueueEnQueueStub(unsigned int devId, unsigned int qid, void *mbuf)
{
    halMbufFreeStub(static_cast<Mbuf *>(mbuf));
    return DRV_ERROR_NONE;
}

int halMbufAllocStub(uint64_t size, Mbuf **mbuf)
{
    MbufImpl *mbufImpl = new (std::nothrow) MbufImpl();
    memset_s(mbufImpl, sizeof(MbufImpl), 0, sizeof(MbufImpl));
    mbufImpl->mbufSize = size;
    *mbuf = reinterpret_cast<Mbuf *>(mbufImpl);
    return DRV_ERROR_NONE;
}

drvError_t halQueueDeQueueBuffStub(unsigned int devId, unsigned int qid, struct buff_iovec *vector, int timeout)
{
    auto tensorDesc = static_cast<RuntimeTensorDesc *>(vector->ptr[0].iovec_base);
    tensorDesc->dtype = static_cast<int64_t>(TensorDataType::DT_INT8);
    tensorDesc->shape[0] = 1;
    tensorDesc->shape[1] = 1024;
    return DRV_ERROR_NONE;
}

drvError_t halQueuePeekStub(unsigned int devId, unsigned int qid, uint64_t *buf_len, int timeout)
{
    *buf_len = sizeof(RuntimeTensorDesc) + 1024;
    return DRV_ERROR_NONE;
}
}
class FlowModelImplUTest : public testing::Test {
protected:
    static void SetUpTestCase() {
        // reset device info
        GlobalConfig::Instance().SetPhyDeviceId(-1);
        GlobalConfig::Instance().SetDeviceId(0);
    }

    static void TearDownTestCase() {
        // reset device info
        GlobalConfig::Instance().SetPhyDeviceId(-1);
        GlobalConfig::Instance().SetDeviceId(0);
    }
    virtual void SetUp()
    {
        backIsOnDevice_ = GlobalConfig::Instance().IsOnDevice();
        GlobalConfig::Instance().SetPhyDeviceId(-1);
        MOCKER(halMbufAllocEx).defaults().will(invoke(halMbufAllocExStub));
        MOCKER(halMbufFree).defaults().will(invoke(halMbufFreeStub));
        MOCKER(halMbufGetBuffAddr).defaults().will(invoke(halMbufGetBuffAddrStub));
        MOCKER(halMbufGetBuffSize).defaults().will(invoke(halMbufGetBuffSizeStub));
        MOCKER(halMbufSetDataLen).defaults().will(invoke(halMbufSetDataLenStub));
        MOCKER(halMbufGetPrivInfo).defaults().will(invoke(halMbufGetPrivInfoStub));
        MOCKER(halMbufGetDataLen).defaults().will(invoke(halMbufGetDataLenStub));
        MOCKER(halMbufCopyRef).defaults().will(invoke(halMbufCopyRefStub));
        MOCKER(halQueueDeQueue).defaults().will(invoke(halQueueDeQueueStub));
        MOCKER(halQueueEnQueue).defaults().will(invoke(halQueueEnQueueStub));
        MOCKER(halMbufAlloc).defaults().will(invoke(halMbufAllocStub));
        MOCKER(halQueuePeek).defaults().will(invoke(halQueuePeekStub));
        MOCKER(halQueueDeQueueBuff).defaults().will(invoke(halQueueDeQueueBuffStub));
    }

    virtual void TearDown()
    {
        GlobalMockObject::verify();
        GlobalConfig::on_device_ = backIsOnDevice_;
    }

private:
    bool backIsOnDevice_ = false;
};

TEST_F(FlowModelImplUTest, Init_test)
{
    FlowModelImpl flowModel(UdfTestHelper::CreateQueueDevInfos({1, 2, 3}),
        UdfTestHelper::CreateQueueDevInfos({4, 5}));
    auto ret = flowModel.Init();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
}

TEST_F(FlowModelImplUTest, Init_attach_failed)
{
    FlowModelImpl flowModel(UdfTestHelper::CreateQueueDevInfos({1, 2}),
        UdfTestHelper::CreateQueueDevInfos({3}));
    MOCKER(halQueueAttach).stubs().will(returnValue(DRV_ERROR_NONE)).then(returnValue(DRV_ERROR_INNER_ERR));
    auto ret = flowModel.Init();
    EXPECT_NE(ret, FLOW_FUNC_SUCCESS);

    MOCKER(halQueueAttach).stubs().will(returnValue(DRV_ERROR_NONE)).then(returnValue(DRV_ERROR_NONE)).then(
        returnValue(DRV_ERROR_INNER_ERR));
    ret = flowModel.Init();
    EXPECT_NE(ret, FLOW_FUNC_SUCCESS);
}

TEST_F(FlowModelImplUTest, RunFlowGraph)
{
    FlowModelImpl flowModel(UdfTestHelper::CreateQueueDevInfos({1}),
        UdfTestHelper::CreateQueueDevInfos({3, 4}));
    auto ret = flowModel.Init();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    MbufHead headMsg;
    auto input = MbufFlowMsg::AllocTensorMsg({0}, TensorDataType::DT_INT32, 0, headMsg, true);
    std::vector<std::shared_ptr<FlowMsg>> outputMsgs;
    ret = flowModel.Run({input}, outputMsgs, 0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    EXPECT_EQ(outputMsgs.size(), 2);
}

TEST_F(FlowModelImplUTest, RunFlowGraphAlign)
{
    std::unique_ptr<DataAligner> dataAligner;
    dataAligner.reset(new(std::nothrow) DataAligner(2, 10, 1000, false));
    FlowModelImpl flowModel(UdfTestHelper::CreateQueueDevInfos({1}),
        UdfTestHelper::CreateQueueDevInfos({3, 4}), std::move(dataAligner));
    auto ret = flowModel.Init();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    MbufHead headMsg;
    auto input = MbufFlowMsg::AllocTensorMsg({0}, TensorDataType::DT_INT32, 0, headMsg, true);
    std::vector<std::shared_ptr<FlowMsg>> outputMsgs;
    ret = flowModel.Run({input}, outputMsgs, 0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    EXPECT_EQ(outputMsgs.size(), 2);
}

TEST_F(FlowModelImplUTest, RunFlowGraph_Dequeue_failed_timeout_zero)
{
    MOCKER(halQueueDeQueue).stubs().will(returnValue(DRV_ERROR_INNER_ERR));
    FlowModelImpl flowModel(UdfTestHelper::CreateQueueDevInfos({1}),
        UdfTestHelper::CreateQueueDevInfos({3, 4}));
    auto ret = flowModel.Init();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    MbufHead headMsg;
    auto input = MbufFlowMsg::AllocTensorMsg({0}, TensorDataType::DT_INT32, 0, headMsg, true);
    std::vector<std::shared_ptr<FlowMsg>> outputMsgs;
    ret = flowModel.Run({input}, outputMsgs, 0);
    EXPECT_NE(ret, FLOW_FUNC_SUCCESS);
}

TEST_F(FlowModelImplUTest, RunFlowGraph_Dequeue_failed_timeout_not_zero)
{
    MOCKER(halQueueDeQueue).stubs().will(returnValue(DRV_ERROR_INNER_ERR));
    FlowModelImpl flowModel(UdfTestHelper::CreateQueueDevInfos({1}),
        UdfTestHelper::CreateQueueDevInfos({3, 4}));
    auto ret = flowModel.Init();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    MbufHead headMsg;
    auto input = MbufFlowMsg::AllocTensorMsg({0}, TensorDataType::DT_INT32, 0, headMsg, true);
    std::vector<std::shared_ptr<FlowMsg>> outputMsgs;
    ret = flowModel.Run({input}, outputMsgs, 1000);
    EXPECT_NE(ret, FLOW_FUNC_SUCCESS);
}

TEST_F(FlowModelImplUTest, RunFlowGraph_on_device)
{
    GlobalConfig::on_device_ = true;
    FlowModelImpl flowModel(UdfTestHelper::CreateQueueDevInfos({1}),
        UdfTestHelper::CreateQueueDevInfos({3, 4}));
    auto ret = flowModel.Init();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    MbufHead headMsg;
    auto input = MbufFlowMsg::AllocTensorMsg({0}, TensorDataType::DT_INT32, 0, headMsg, true);
    std::vector<std::shared_ptr<FlowMsg>> outputMsgs;
    ret = flowModel.Run({input}, outputMsgs, 0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    EXPECT_EQ(outputMsgs.size(), 2);
}

TEST_F(FlowModelImplUTest, RunFlowGraph_first_empty)
{
    GlobalConfig::Instance().SetExitFlag(false);
    MOCKER(halQueueDeQueue).stubs().will(repeat(DRV_ERROR_QUEUE_EMPTY, 2)).then(invoke(halQueueDeQueueStub));
    FlowModelImpl flowModel(UdfTestHelper::CreateQueueDevInfos({1}),
        UdfTestHelper::CreateQueueDevInfos({3, 4}));
    auto ret = flowModel.Init();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    MbufHead headMsg;
    auto input = MbufFlowMsg::AllocTensorMsg({0}, TensorDataType::DT_INT32, 0, headMsg, true);
    std::vector<std::shared_ptr<FlowMsg>> outputMsgs;
    ret = flowModel.Run({input}, outputMsgs, 1000);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    EXPECT_EQ(outputMsgs.size(), 2);
}

TEST_F(FlowModelImplUTest, RunFlowGraph_first_empty_on_device)
{
    GlobalConfig::Instance().SetExitFlag(false);
    GlobalConfig::on_device_ = true;
    MOCKER(halQueueDeQueue).stubs().will(repeat(DRV_ERROR_QUEUE_EMPTY, 2)).then(invoke(halQueueDeQueueStub));
    FlowModelImpl flowModel(UdfTestHelper::CreateQueueDevInfos({1}),
        UdfTestHelper::CreateQueueDevInfos({3, 4}));
    auto ret = flowModel.Init();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    MbufHead headMsg;
    auto input = MbufFlowMsg::AllocTensorMsg({0}, TensorDataType::DT_INT32, 0, headMsg, true);
    std::vector<std::shared_ptr<FlowMsg>> outputMsgs;
    ret = flowModel.Run({input}, outputMsgs, 1000);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    EXPECT_EQ(outputMsgs.size(), 2);
}

TEST_F(FlowModelImplUTest, RunFlowGraph_dequeue_empty_0_timeout)
{
    MOCKER(halQueueDeQueue).stubs().will(repeat(DRV_ERROR_QUEUE_EMPTY, 2)).then(invoke(halQueueDeQueueStub));
    FlowModelImpl flowModel(UdfTestHelper::CreateQueueDevInfos({1}),
        UdfTestHelper::CreateQueueDevInfos({3, 4}));
    auto ret = flowModel.Init();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    MbufHead headMsg;
    auto input = MbufFlowMsg::AllocTensorMsg({0}, TensorDataType::DT_INT32, 0, headMsg, true);
    std::vector<std::shared_ptr<FlowMsg>> outputMsgs;
    ret = flowModel.Run({input}, outputMsgs, 0);
    EXPECT_NE(ret, FLOW_FUNC_SUCCESS);
}


TEST_F(FlowModelImplUTest, RunFlowGraph_dequeue_empty_wait_timeout)
{
    MOCKER(halQueueDeQueue).stubs().will(returnValue(DRV_ERROR_QUEUE_EMPTY));
    MOCKER(halEschedWaitEvent).stubs().will(returnValue(DRV_ERROR_SCHED_WAIT_TIMEOUT));
    FlowModelImpl flowModel(UdfTestHelper::CreateQueueDevInfos({1}),
        UdfTestHelper::CreateQueueDevInfos({3, 4}));
    auto ret = flowModel.Init();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    MbufHead headMsg;
    auto input = MbufFlowMsg::AllocTensorMsg({0}, TensorDataType::DT_INT32, 0, headMsg, true);
    std::vector<std::shared_ptr<FlowMsg>> outputMsgs;
    ret = flowModel.Run({input}, outputMsgs, 2000);
    EXPECT_NE(ret, FLOW_FUNC_SUCCESS);
}

TEST_F(FlowModelImplUTest, RunFlowGraph_Dequeue_failed_raise_exception)
{
    MOCKER(halQueueDeQueue).stubs().will(returnValue(DRV_ERROR_QUEUE_EMPTY));
    MOCKER(halEschedWaitEvent).stubs().will(returnValue(DRV_ERROR_SCHED_WAIT_TIMEOUT));
    std::unique_ptr<DataAligner> dataAligner;
    dataAligner.reset(new(std::nothrow) DataAligner(2, 10, 1000, false));
    FlowModelImpl flowModel(UdfTestHelper::CreateQueueDevInfos({1}),
        UdfTestHelper::CreateQueueDevInfos({3, 4}), std::move(dataAligner));
    auto ret = flowModel.Init();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    MbufHead headMsg;
    auto input = MbufFlowMsg::AllocTensorMsg({0}, TensorDataType::DT_INT32, 0, headMsg, true);
    input->SetTransactionIdInner(2);
    flowModel.can_send_event_ = true;
    flowModel.current_trans_id_ = 2;
    flowModel.AddExceptionTransId(1);
    flowModel.AddExceptionTransId(2);
    flowModel.AddExceptionTransId(3);
    std::vector<std::shared_ptr<FlowMsg>> outputMsgs;
    ret = flowModel.Run({input}, outputMsgs, 1000);
    EXPECT_NE(ret, FLOW_FUNC_SUCCESS);
    flowModel.DeleteExceptionTransId(3);
}

TEST_F(FlowModelImplUTest, RunFlowGraph_dequeue_empty_while_suspend)
{
    auto status_back = GlobalConfig::Instance().GetAbnormalStatus();
    GlobalConfig::Instance().SetAbnormalStatus(true);
    MOCKER(halQueueDeQueue).stubs().will(returnValue(DRV_ERROR_QUEUE_EMPTY));
    MOCKER(halEschedWaitEvent).stubs().will(returnValue(DRV_ERROR_SCHED_WAIT_TIMEOUT));
    FlowModelImpl flowModel(UdfTestHelper::CreateQueueDevInfos({1}),
        UdfTestHelper::CreateQueueDevInfos({3, 4}));
    auto ret = flowModel.Init();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    MbufHead headMsg;
    auto input = MbufFlowMsg::AllocTensorMsg({0}, TensorDataType::DT_INT32, 0, headMsg, true);
    std::vector<std::shared_ptr<FlowMsg>> outputMsgs;
    ret = flowModel.Run({input}, outputMsgs, 2000);
    EXPECT_EQ(ret, FLOW_FUNC_STATUS_REDEPLOYING);
    GlobalConfig::Instance().SetAbnormalStatus(status_back);
}

TEST_F(FlowModelImplUTest, Run_param_check)
{
    FlowModelImpl flowModel(UdfTestHelper::CreateQueueDevInfos({1}),
        UdfTestHelper::CreateQueueDevInfos({3, 4}));
    auto ret = flowModel.Init();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    std::vector<std::shared_ptr<FlowMsg>> outputMsgs;
    ret = flowModel.Run({nullptr}, outputMsgs, 1000);
    EXPECT_NE(ret, FLOW_FUNC_SUCCESS);
}

TEST_F(FlowModelImplUTest, RunFlowGraph_enqueue_full)
{
    MOCKER(halQueueEnQueue).stubs().will(returnValue(DRV_ERROR_QUEUE_FULL));
    FlowModelImpl flowModel(UdfTestHelper::CreateQueueDevInfos({1}),
        UdfTestHelper::CreateQueueDevInfos({3, 4}));
    auto ret = flowModel.Init();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    MbufHead headMsg;
    auto input = MbufFlowMsg::AllocTensorMsg({0}, TensorDataType::DT_INT32, 0, headMsg, true);
    std::vector<std::shared_ptr<FlowMsg>> outputMsgs;
    ret = flowModel.Run({input}, outputMsgs, 1000);
    EXPECT_EQ(ret, FLOW_FUNC_FAILED);
}

TEST_F(FlowModelImplUTest, RunFlowGraph_with_proxy)
{
    GlobalConfig::Instance().SetPhyDeviceId(0);
    FlowModelImpl flowModel(UdfTestHelper::CreateQueueDevInfos({1}, Common::kDeviceTypeNpu, 1, true),
        UdfTestHelper::CreateQueueDevInfos({3, 4}, Common::kDeviceTypeNpu, 1, true));
    auto ret = flowModel.Init();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    MbufHead headMsg;
    auto input = MbufFlowMsg::AllocTensorMsg({0}, TensorDataType::DT_INT32, 0, headMsg, true);
    std::vector<std::shared_ptr<FlowMsg>> outputMsgs;
    ret = flowModel.Run({input}, outputMsgs, 0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    EXPECT_EQ(outputMsgs.size(), 2);
}
}