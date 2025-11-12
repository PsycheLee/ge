/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include <thread>
#include "gtest/gtest.h"
#include "securec.h"
#include "ascend_hal.h"
#include "mockcpp/mockcpp.hpp"
#include "flow_func/mbuf_flow_msg_queue.h"
#include "flow_func/mbuf_flow_msg.h"
#include "config/global_config.h"
#include "flow_func/flow_func_config_manager.h"
#include "reader_writer/queue_wrapper.h"
#include "common/inner_error_codes.h"
#include "utils/udf_test_helper.h"
#include "common/common_define.h"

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
    MbufImpl *mbufImpl = new (std::nothrow) MbufImpl();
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

drvError_t halQueueGetStatusStub(
    unsigned int devId, unsigned int qid, QUEUE_QUERY_ITEM queryItem, unsigned int len, void *data)
{
    *static_cast<int32_t *>(data) = 128;
    return DRV_ERROR_NONE;
}
}
class MbufFlowMsgQueueUTest : public testing::Test {
protected:
    virtual void SetUp()
    {
        MOCKER(halMbufAllocEx).defaults().will(invoke(halMbufAllocExStub));
        MOCKER(halMbufFree).defaults().will(invoke(halMbufFreeStub));
        MOCKER(halMbufGetBuffAddr).defaults().will(invoke(halMbufGetBuffAddrStub));
        MOCKER(halQueueDeQueue).defaults().will(invoke(halQueueDeQueueStub));
    }

    virtual void TearDown()
    {
        GlobalMockObject::verify();
    }

    QueueDevInfo queueDevInfo_ = UdfTestHelper::CreateQueueDevInfo(0);
    QueueDevInfo proxyQueueDevInfo_ = UdfTestHelper::CreateQueueDevInfo(1, Common::kDeviceTypeNpu, 0, true);
    std::shared_ptr<QueueWrapper> queueWrapper_ = std::make_shared<QueueWrapper>(0 ,0);
};

TEST_F(MbufFlowMsgQueueUTest, dequeue_timeout_zero_queue_empty)
{
    MOCKER(halQueueDeQueue).stubs().will(returnValue(DRV_ERROR_QUEUE_EMPTY));
    MbufFlowMsgQueue mbufFlowMsgQueue(queueWrapper_, queueDevInfo_);
    std::shared_ptr<FlowMsg> flowMsg;
    auto ret = mbufFlowMsgQueue.Dequeue(flowMsg, 0);
    EXPECT_NE(ret, FLOW_FUNC_SUCCESS);
}

TEST_F(MbufFlowMsgQueueUTest, dequeue_timeout_zero_failed)
{
    MOCKER(halQueueDeQueue).stubs().will(returnValue(DRV_ERROR_NOT_SUPPORT));
    MbufFlowMsgQueue mbufFlowMsgQueue(queueWrapper_, queueDevInfo_);
    std::shared_ptr<FlowMsg> flowMsg;
    auto ret = mbufFlowMsgQueue.Dequeue(flowMsg, 0);
    EXPECT_EQ(ret, FLOW_FUNC_ERR_QUEUE_ERROR);
}

TEST_F(MbufFlowMsgQueueUTest, dequeue_timeout_zero_mbuf_init_failed)
{
    MOCKER_CPP(&MbufFlowMsg::Init).stubs().will(returnValue(FLOW_FUNC_FAILED));
    MbufFlowMsgQueue mbufFlowMsgQueue(queueWrapper_, queueDevInfo_);
    std::shared_ptr<FlowMsg> flowMsg;
    auto ret = mbufFlowMsgQueue.Dequeue(flowMsg, 0);
    EXPECT_EQ(ret, FLOW_FUNC_FAILED);
}

TEST_F(MbufFlowMsgQueueUTest, dequeue_timeout_zero_success)
{
    MOCKER_CPP(&MbufFlowMsg::Init).stubs().will(returnValue(FLOW_FUNC_SUCCESS));
    MbufFlowMsgQueue mbufFlowMsgQueue(queueWrapper_, queueDevInfo_);
    std::shared_ptr<FlowMsg> flowMsg;
    auto ret = mbufFlowMsgQueue.Dequeue(flowMsg, 0);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
}

TEST_F(MbufFlowMsgQueueUTest, dequeue_timeout_none_zero_success)
{
    MOCKER(halQueueDeQueue).stubs().will(returnValue(DRV_ERROR_QUEUE_EMPTY)).then(invoke(halQueueDeQueueStub));
    MOCKER_CPP(&MbufFlowMsg::Init).stubs().will(returnValue(FLOW_FUNC_SUCCESS));
    MbufFlowMsgQueue mbufFlowMsgQueue(queueWrapper_, queueDevInfo_);
    std::shared_ptr<FlowMsg> flowMsg;
    auto ret = mbufFlowMsgQueue.Dequeue(flowMsg, -1);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
}

TEST_F(MbufFlowMsgQueueUTest, dequeue_timeout_none_zero_failed)
{
    GlobalConfig::Instance().SetExitFlag(false);
    MOCKER(halQueueDeQueue).stubs().will(returnValue(DRV_ERROR_QUEUE_EMPTY));
    MOCKER_CPP(&MbufFlowMsg::Init).stubs().will(returnValue(FLOW_FUNC_SUCCESS));
    MOCKER(halQueueSubEvent).stubs().will(returnValue(DRV_ERROR_NOT_SUPPORT)).then(returnValue(DRV_ERROR_NONE));
    std::shared_ptr<FlowMsg> flowMsg;
    MbufFlowMsgQueue mbufFlowMsgProxyQueue(queueWrapper_, proxyQueueDevInfo_);  // proxy queue
    auto ret = mbufFlowMsgProxyQueue.Dequeue(flowMsg, 1);
    EXPECT_EQ(ret, FLOW_FUNC_ERR_TIME_OUT_ERROR);
    MbufFlowMsgQueue mbufFlowMsgQueue(queueWrapper_, queueDevInfo_);
    ret = mbufFlowMsgQueue.Dequeue(flowMsg, 1);
    EXPECT_EQ(ret, FLOW_FUNC_ERR_EVENT_ERROR);
    ret = mbufFlowMsgQueue.Dequeue(flowMsg, 1);
    EXPECT_EQ(ret, FLOW_FUNC_ERR_TIME_OUT_ERROR);
    auto status = FlowFuncConfigManager::GetConfig()->GetAbnormalStatus();
    EXPECT_FALSE(status);
    GlobalConfig::Instance().SetAbnormalStatus(true);
    FlowFuncConfigManager::SetConfig(
        std::shared_ptr<FlowFuncConfig>(&GlobalConfig::Instance(), [](FlowFuncConfig *) {}));
    status = FlowFuncConfigManager::GetConfig()->GetAbnormalStatus();
    EXPECT_TRUE(status);
    ret = mbufFlowMsgQueue.Dequeue(flowMsg, 1);
    EXPECT_EQ(ret, FLOW_FUNC_STATUS_REDEPLOYING);
    GlobalConfig::Instance().SetAbnormalStatus(false);
    GlobalConfig::Instance().SetExitFlag(true);
    ret = mbufFlowMsgQueue.Dequeue(flowMsg, 1);
    EXPECT_EQ(ret, FLOW_FUNC_STATUS_EXIT);
    GlobalConfig::Instance().SetExitFlag(false);
}

TEST_F(MbufFlowMsgQueueUTest, query_depth_success)
{
    MbufFlowMsgQueue mbufFlowMsgQueue(queueWrapper_, queueDevInfo_);
    MOCKER(halQueueGetStatus).stubs().will(returnValue(DRV_ERROR_NOT_SUPPORT)).then(invoke(halQueueGetStatusStub));
    auto qDepth = mbufFlowMsgQueue.Depth();
    EXPECT_EQ(qDepth, 0);
    qDepth = mbufFlowMsgQueue.Depth();
    EXPECT_EQ(qDepth, 128);
}

TEST_F(MbufFlowMsgQueueUTest, query_size_success)
{
    MOCKER_CPP(&QueueWrapper::QueryQueueSize).stubs().will(returnValue(1));
    MbufFlowMsgQueue mbufFlowMsgQueue(queueWrapper_, queueDevInfo_);
    auto qSize = mbufFlowMsgQueue.Size();
    EXPECT_EQ(qSize, 1);
}

TEST_F(MbufFlowMsgQueueUTest, discard_all_input_data_failed)
{
    MOCKER_CPP(&QueueWrapper::DiscardMbuf).stubs().will(returnValue(HICAID_ERR_QUEUE_FAILED));
    MbufFlowMsgQueue mbufFlowMsgQueue(queueWrapper_, queueDevInfo_);
    mbufFlowMsgQueue.DiscardAllInputData();
    EXPECT_FALSE(mbufFlowMsgQueue.StatusOk());
}
}