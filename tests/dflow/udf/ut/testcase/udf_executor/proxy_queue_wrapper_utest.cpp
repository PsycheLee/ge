/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include "gtest/gtest.h"
#include "ascend_hal.h"
#include "mockcpp/mockcpp.hpp"
#include "common/data_utils.h"
#include "reader_writer/proxy_queue_wrapper.h"
#include "common/inner_error_codes.h"

namespace FlowFunc {
namespace {
struct MbufImpl {
    uint8_t reserveHead[256];
    uint8_t data[2048];
};
}
class ProxyQueueWrapperDataUtilUTest : public testing::Test {
protected:
    virtual void SetUp()
    {
    }

    virtual void TearDown()
    {
        GlobalMockObject::verify();
    }

    ProxyQueueWrapper proxyQueueWrapper_{0, 0};
};

TEST_F(ProxyQueueWrapperDataUtilUTest, Enqueue_param_check)
{
    auto ret = proxyQueueWrapper_.Enqueue(nullptr);
    EXPECT_NE(ret, HICAID_SUCCESS);
}

TEST_F(ProxyQueueWrapperDataUtilUTest, Enqueue_halMbufGetPrivInfo_failed)
{
    MbufImpl impl;
    Mbuf *buf = (Mbuf *)&impl;
    MOCKER(halMbufGetPrivInfo).stubs().will(returnValue(static_cast<int32_t>(DRV_ERROR_INNER_ERR)));
    auto ret = proxyQueueWrapper_.Enqueue(buf);
    EXPECT_NE(ret, HICAID_SUCCESS);
}

TEST_F(ProxyQueueWrapperDataUtilUTest, Enqueue_halMbufGetBuffAddr_failed)
{
    MbufImpl impl;
    Mbuf *buf = (Mbuf *)&impl;
    MOCKER(halMbufGetPrivInfo).stubs().will(returnValue(static_cast<int32_t>(DRV_ERROR_NONE)));
    MOCKER(halMbufGetBuffAddr).stubs().will(returnValue(static_cast<int32_t>(DRV_ERROR_INNER_ERR)));
    auto ret = proxyQueueWrapper_.Enqueue(buf);
    EXPECT_NE(ret, HICAID_SUCCESS);
}

TEST_F(ProxyQueueWrapperDataUtilUTest, Enqueue_halMbufGetDataLen_failed)
{
    MbufImpl impl;
    Mbuf *buf = (Mbuf *)&impl;
    MOCKER(halMbufGetPrivInfo).stubs().will(returnValue(static_cast<int32_t>(DRV_ERROR_NONE)));
    MOCKER(halMbufGetBuffAddr).stubs().will(returnValue(static_cast<int32_t>(DRV_ERROR_NONE)));
    MOCKER(halMbufGetDataLen).stubs().will(returnValue(static_cast<int32_t>(DRV_ERROR_INNER_ERR)));
    auto ret = proxyQueueWrapper_.Enqueue(buf);
    EXPECT_NE(ret, HICAID_SUCCESS);
}

TEST_F(ProxyQueueWrapperDataUtilUTest, Enqueue_halQueueEnQueueBuff_failed)
{
    MbufImpl impl;
    Mbuf *buf = (Mbuf *)&impl;
    MOCKER(halMbufGetPrivInfo).stubs().will(returnValue(static_cast<int32_t>(DRV_ERROR_NONE)));
    MOCKER(halMbufGetBuffAddr).stubs().will(returnValue(static_cast<int32_t>(DRV_ERROR_NONE)));
    MOCKER(halMbufGetDataLen).stubs().will(returnValue(static_cast<int32_t>(DRV_ERROR_NONE)));
    MOCKER(halQueueEnQueueBuff).stubs().will(returnValue(static_cast<int32_t>(DRV_ERROR_INNER_ERR)));
    auto ret = proxyQueueWrapper_.Enqueue(buf);
    EXPECT_NE(ret, HICAID_SUCCESS);
}

TEST_F(ProxyQueueWrapperDataUtilUTest, Enqueue_halQueueEnQueueBuff_full)
{
    MbufImpl impl;
    Mbuf *buf = (Mbuf *)&impl;
    MOCKER(halMbufGetPrivInfo).stubs().will(returnValue(static_cast<int32_t>(DRV_ERROR_NONE)));
    MOCKER(halMbufGetBuffAddr).stubs().will(returnValue(static_cast<int32_t>(DRV_ERROR_NONE)));
    MOCKER(halMbufGetDataLen).stubs().will(returnValue(static_cast<int32_t>(DRV_ERROR_NONE)));
    MOCKER(halQueueEnQueueBuff).stubs().will(returnValue(static_cast<int32_t>(DRV_ERROR_QUEUE_FULL)));
    auto ret = proxyQueueWrapper_.Enqueue(buf);
    EXPECT_EQ(ret, HICAID_ERR_QUEUE_FULL);
}

TEST_F(ProxyQueueWrapperDataUtilUTest, Enqueue_SUCCESS)
{
    MbufImpl impl;
    Mbuf *buf = (Mbuf *)&impl;
    MOCKER(halMbufGetPrivInfo).stubs().will(returnValue(static_cast<int32_t>(DRV_ERROR_NONE)));
    MOCKER(halMbufGetBuffAddr).stubs().will(returnValue(static_cast<int32_t>(DRV_ERROR_NONE)));
    MOCKER(halMbufGetDataLen).stubs().will(returnValue(static_cast<int32_t>(DRV_ERROR_NONE)));
    MOCKER(halQueueEnQueueBuff).stubs().will(returnValue(static_cast<int32_t>(DRV_ERROR_NONE)));
    MOCKER(halMbufFree).stubs().will(returnValue(static_cast<int32_t>(DRV_ERROR_NONE)));
    auto ret = proxyQueueWrapper_.Enqueue(buf);
    EXPECT_EQ(ret, HICAID_SUCCESS);
}

TEST_F(ProxyQueueWrapperDataUtilUTest, Dequeue_halQueuePeek_empty)
{
    Mbuf *buf = nullptr;
    MOCKER(halQueuePeek).stubs().will(returnValue(DRV_ERROR_QUEUE_EMPTY));
    auto ret = proxyQueueWrapper_.Dequeue(buf);
    EXPECT_EQ(ret, HICAID_ERR_QUEUE_EMPTY);
}

TEST_F(ProxyQueueWrapperDataUtilUTest, Dequeue_halQueuePeek_failed)
{
    Mbuf *buf = nullptr;
    MOCKER(halQueuePeek).stubs().will(returnValue(DRV_ERROR_INNER_ERR));
    auto ret = proxyQueueWrapper_.Dequeue(buf);
    EXPECT_NE(ret, HICAID_SUCCESS);
}

TEST_F(ProxyQueueWrapperDataUtilUTest, Dequeue_halMbufAlloc_failed)
{
    Mbuf *buf = nullptr;
    MOCKER(halQueuePeek).stubs().will(returnValue(DRV_ERROR_NONE));
    MOCKER(halMbufAlloc).stubs().will(returnValue(static_cast<int32_t>(DRV_ERROR_INNER_ERR)));
    auto ret = proxyQueueWrapper_.Dequeue(buf);
    EXPECT_NE(ret, HICAID_SUCCESS);
}

TEST_F(ProxyQueueWrapperDataUtilUTest, Dequeue_halMbufGetPrivInfo_failed)
{
    Mbuf *buf = nullptr;
    MOCKER(halQueuePeek).stubs().will(returnValue(DRV_ERROR_NONE));
    MOCKER(halMbufAlloc).stubs().will(returnValue(static_cast<int32_t>(DRV_ERROR_NONE)));
    MOCKER(halMbufFree).stubs().will(returnValue(static_cast<int32_t>(DRV_ERROR_NONE)));
    MOCKER(halMbufGetPrivInfo).stubs().will(returnValue(static_cast<int32_t>(DRV_ERROR_INNER_ERR)));
    auto ret = proxyQueueWrapper_.Dequeue(buf);
    EXPECT_NE(ret, HICAID_SUCCESS);
}

TEST_F(ProxyQueueWrapperDataUtilUTest, Dequeue_halQueueDeQueueBuff_failed)
{
    Mbuf *buf = nullptr;
    MOCKER(halQueuePeek).stubs().will(returnValue(DRV_ERROR_NONE));
    MOCKER(halMbufAlloc).stubs().will(returnValue(static_cast<int32_t>(DRV_ERROR_NONE)));
    MOCKER(halMbufFree).stubs().will(returnValue(static_cast<int32_t>(DRV_ERROR_NONE)));
    MOCKER(halMbufGetPrivInfo).stubs().will(returnValue(static_cast<int32_t>(DRV_ERROR_NONE)));
    MOCKER(halQueueDeQueueBuff).stubs().will(returnValue(DRV_ERROR_INNER_ERR));
    auto ret = proxyQueueWrapper_.Dequeue(buf);
    EXPECT_NE(ret, HICAID_SUCCESS);
}

TEST_F(ProxyQueueWrapperDataUtilUTest, Dequeue_success)
{
    Mbuf *buf = nullptr;
    MOCKER(halQueuePeek).stubs().will(returnValue(DRV_ERROR_NONE));
    MOCKER(halMbufAlloc).stubs().will(returnValue(static_cast<int32_t>(DRV_ERROR_NONE)));
    MOCKER(halMbufFree).stubs().will(returnValue(static_cast<int32_t>(DRV_ERROR_NONE)));
    MOCKER(halMbufGetPrivInfo).stubs().will(returnValue(static_cast<int32_t>(DRV_ERROR_NONE)));
    MOCKER(halQueueDeQueueBuff).stubs().will(returnValue(DRV_ERROR_NONE));
    auto ret = proxyQueueWrapper_.Dequeue(buf);
    EXPECT_EQ(ret, HICAID_SUCCESS);
}

TEST_F(ProxyQueueWrapperDataUtilUTest, DiscardMbuffOnce_success)
{
    Mbuf *buf = nullptr;
    MOCKER(halQueuePeek).stubs().will(returnValue(DRV_ERROR_NONE)).then(returnValue(DRV_ERROR_QUEUE_EMPTY));
    MOCKER(halMbufAlloc).stubs().will(returnValue(static_cast<int32_t>(DRV_ERROR_NONE)));
    MOCKER(halMbufFree).stubs().will(returnValue(static_cast<int32_t>(DRV_ERROR_NONE)));
    MOCKER(halMbufGetPrivInfo).stubs().will(returnValue(static_cast<int32_t>(DRV_ERROR_NONE)));
    MOCKER(halQueueDeQueueBuff).stubs().will(returnValue(DRV_ERROR_NONE));
    auto ret = proxyQueueWrapper_.DiscardMbuf();
    EXPECT_EQ(ret, HICAID_SUCCESS);
}

}