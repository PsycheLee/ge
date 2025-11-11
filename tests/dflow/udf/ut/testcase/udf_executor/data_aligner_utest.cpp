/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include "gtest/gtest.h"
#include "securec.h"
#include "ascend_hal.h"
#include "reader_writer/data_aligner.h"
#include "common/scope_guard.h"
#include "flow_func/mbuf_flow_msg.h"
#include "mockcpp/mockcpp.hpp"
#include "common/inner_error_codes.h"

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

int halMbufGetPrivInfoStub(Mbuf *mbuf, void **priv, unsigned int *size)
{
    MbufImpl *mbufImpl = reinterpret_cast<MbufImpl *>(mbuf);
    // start from first byte.
    *priv = &mbufImpl->reserveHead;
    *size = 256;
    return DRV_ERROR_NONE;
}
}
class DataAlignerUTest : public testing::Test {
protected:
    virtual void SetUp()
    {
        MOCKER(halMbufAllocEx).defaults().will(invoke(halMbufAllocExStub));
        MOCKER(halMbufFree).defaults().will(invoke(halMbufFreeStub));
        MOCKER(halMbufGetPrivInfo).defaults().will(invoke(halMbufGetPrivInfoStub));
    }

    virtual void TearDown()
    {
        GlobalMockObject::verify();
    }
};

TEST_F(DataAlignerUTest, PushAndAlignData_param_check)
{
    size_t queueNum = 5;
    DataAligner dataAligner(queueNum, 100, 30 * 1000, false);
    std::vector<Mbuf *> dataList;
    EXPECT_NE(dataAligner.PushAndAlignData(0, nullptr, dataList), HICAID_SUCCESS);
    MbufImpl mbufImpl{};
    Mbuf *mbuf = reinterpret_cast<Mbuf *>( &mbufImpl);
    EXPECT_NE(dataAligner.PushAndAlignData(queueNum, mbuf, dataList), HICAID_SUCCESS);
}

TEST_F(DataAlignerUTest, aligned_already)
{
    constexpr size_t queueNum = 4;
    std::vector<Mbuf *> dataList;
    dataList.reserve(queueNum);
    ScopeGuard guard([&dataList]() {
        for (auto *&mbuf:dataList) {
            if (mbuf != nullptr) {
                halMbufFree(mbuf);
                mbuf = nullptr;
            }
        }
    });

    DataAligner dataAligner(queueNum, 100, 30 * 1000, false);
    for (int32_t i = 0; i < queueNum; ++i) {
        Mbuf *mbuf = nullptr;
        halMbufAllocExStub(1, 0, 0, 0, &mbuf);
        MbufImpl *mbufImpl = (MbufImpl *)mbuf;
        mbufImpl->headMsg.trans_id = 1;
        mbufImpl->headMsg.data_label = 1;

        if (i < queueNum - 1) {
            EXPECT_EQ(dataAligner.PushAndAlignData(i, mbuf, dataList), HICAID_SUCCESS);
            EXPECT_TRUE(dataList.empty());
            EXPECT_EQ(dataAligner.GetWaitAlignDataSize(), 1);
        } else {
            EXPECT_EQ(dataAligner.PushAndAlignData(i, mbuf, dataList), HICAID_SUCCESS);
            EXPECT_FALSE(dataList.empty());
            EXPECT_EQ(dataAligner.GetWaitAlignDataSize(), 0);
        }
    }
}

TEST_F(DataAlignerUTest, not_aligned)
{
    constexpr size_t queueNum = 4;
    std::vector<Mbuf *> dataList;
    dataList.reserve(queueNum);
    ScopeGuard guard([&dataList]() {
        for (auto *&mbuf:dataList) {
            if (mbuf != nullptr) {
                halMbufFree(mbuf);
                mbuf = nullptr;
            }
        }
    });

    DataAligner dataAligner(queueNum, 100, 30 * 1000, false);
    for (int32_t i = 0; i < queueNum; ++i) {
        Mbuf *mbuf = nullptr;
        halMbufAllocExStub(1, 0, 0, 0, &mbuf);
        MbufImpl *mbufImpl = (MbufImpl *)mbuf;
        mbufImpl->headMsg.trans_id = i;
        mbufImpl->headMsg.data_label = 1;

        EXPECT_EQ(dataAligner.PushAndAlignData(i, mbuf, dataList), HICAID_SUCCESS);
        EXPECT_TRUE(dataList.empty());
        EXPECT_EQ(dataAligner.GetWaitAlignDataSize(), i + 1);
    }
}

TEST_F(DataAlignerUTest, cache_aligned)
{
    constexpr size_t queueNum = 3;
    std::vector<Mbuf *> dataList;
    ScopeGuard guard([&dataList]() {
        for (auto *&mbuf:dataList) {
            if (mbuf != nullptr) {
                halMbufFree(mbuf);
                mbuf = nullptr;
            }
        }
    });

    DataAligner dataAligner(queueNum, 100, 30 * 1000, false);
    for (int32_t i = 0; i < queueNum; ++i) {
        Mbuf *mbuf = nullptr;
        halMbufAllocExStub(1, 0, 0, 0, &mbuf);
        MbufImpl *mbufImpl = (MbufImpl *)mbuf;
        mbufImpl->headMsg.trans_id = i;
        mbufImpl->headMsg.data_label = i + 1;
        std::vector<Mbuf *> tmpDataList;
        EXPECT_EQ(dataAligner.PushAndAlignData(i, mbuf, tmpDataList), HICAID_SUCCESS);
        EXPECT_TRUE(tmpDataList.empty());
    }

    for (int32_t i = 0; i < queueNum; ++i) {
        Mbuf *mbuf2 = nullptr;
        halMbufAllocExStub(1, 0, 0, 0, &mbuf2);
        MbufImpl *mbufImpl2 = (MbufImpl *)mbuf2;
        mbufImpl2->headMsg.trans_id = (i + 1) % queueNum;
        mbufImpl2->headMsg.data_label = (i + 1) % queueNum + 1;
        std::vector<Mbuf *> tmpDataList;
        EXPECT_EQ(dataAligner.PushAndAlignData(i, mbuf2, tmpDataList), HICAID_SUCCESS);
        dataList.insert(dataList.end(), tmpDataList.begin(), tmpDataList.end());
    }


    for (int32_t i = 0; i < queueNum; ++i) {
        Mbuf *mbuf3 = nullptr;
        halMbufAllocExStub(1, 0, 0, 0, &mbuf3);
        MbufImpl *mbufImpl3 = (MbufImpl *)mbuf3;
        mbufImpl3->headMsg.trans_id = (i + 2) % queueNum;
        mbufImpl3->headMsg.data_label = (i + 2) % queueNum + 1;
        std::vector<Mbuf *> tmpDataList;
        EXPECT_EQ(dataAligner.PushAndAlignData(i, mbuf3, tmpDataList), HICAID_SUCCESS);
        dataList.insert(dataList.end(), tmpDataList.begin(), tmpDataList.end());
    }

    EXPECT_EQ(dataAligner.GetWaitAlignDataSize(), 0);
    EXPECT_EQ(dataList.size(), 3 * queueNum);
}

TEST_F(DataAlignerUTest, align_repeat)
{
    constexpr size_t queueNum = 3;
    std::vector<std::queue<Mbuf *>> queueList;
    queueList.resize(queueNum);
    std::vector<Mbuf *> alignedList;
    ScopeGuard guard([&queueList, &alignedList]() {
        for (auto &que : queueList) {
            while (!que.empty()) {
                halMbufFree(que.front());
                que.pop();
            }
        }
        for (auto *&mbuf:alignedList) {
            if (mbuf != nullptr) {
                halMbufFree(mbuf);
                mbuf = nullptr;
            }
        }
    });

    DataAligner dataAligner(queueNum, 100, 30 * 1000, false);
    /*
     * queue transid as follow
     *  q1  q2  q3
     *  1   0   0
     *  2   0   0
     *  3   3   3
     *  4   4   4
     *  0   1   1
     *  0   2   2
     */
    for (int32_t i = 0; i < 2; ++i) {
        for (int32_t j = 0; j < queueNum; ++j) {
            Mbuf *mbuf = nullptr;
            halMbufAllocExStub(1, 0, 0, 0, &mbuf);
            MbufImpl *mbufImpl = (MbufImpl *)mbuf;
            if (j == 0) {
                mbufImpl->headMsg.trans_id = i + 1;
            } else {
                mbufImpl->headMsg.trans_id = 0;
            }
            mbufImpl->headMsg.data_label = 0;
            queueList[j].emplace(mbuf);
        }
    }

    for (int32_t i = 0; i < 2; ++i) {
        for (int32_t j = 0; j < queueNum; ++j) {
            Mbuf *mbuf = nullptr;
            halMbufAllocExStub(1, 0, 0, 0, &mbuf);
            MbufImpl *mbufImpl = (MbufImpl *)mbuf;
            mbufImpl->headMsg.trans_id = 3 + i;
            mbufImpl->headMsg.data_label = 0;
            queueList[j].emplace(mbuf);
        }
    }

    for (int32_t i = 0; i < 2; ++i) {
        for (int32_t j = 0; j < queueNum; ++j) {
            Mbuf *mbuf = nullptr;
            halMbufAllocExStub(1, 0, 0, 0, &mbuf);
            MbufImpl *mbufImpl = (MbufImpl *)mbuf;
            if (j != 0) {
                mbufImpl->headMsg.trans_id = i + 1;
            } else {
                mbufImpl->headMsg.trans_id = 0;
            }
            mbufImpl->headMsg.data_label = 0;
            queueList[j].emplace(mbuf);
        }
    }

    size_t maxWaitAlignNum = 0;
    while (true) {
        size_t idx = dataAligner.SelectNextIndex();
        auto &que = queueList[idx];
        if (que.empty()) {
            break;
        }
        std::vector<Mbuf *> tmpDataList;
        EXPECT_EQ(dataAligner.PushAndAlignData(idx, que.front(), tmpDataList), HICAID_SUCCESS);
        size_t waitNum = dataAligner.GetWaitAlignDataSize();
        if (waitNum > maxWaitAlignNum) {
            maxWaitAlignNum = waitNum;
        }
        alignedList.insert(alignedList.cend(), tmpDataList.begin(), tmpDataList.end());
        que.pop();
    }
    EXPECT_EQ(alignedList.size(), 6 * queueNum);
    // wait align trans_id is 0 1 2 3 or 0 1 2 4.
    EXPECT_EQ(maxWaitAlignNum, 4);
    for (auto &que : queueList) {
        EXPECT_TRUE(que.empty());
    }
}

TEST_F(DataAlignerUTest, align_over_limit_no_drop)
{
    constexpr size_t queueNum = 2;
    DataAligner dataAligner(queueNum, 256, 30 * 1000, false);
    for (int count = 0; count < 128; ++count) {
        for (int32_t i = 0; i < queueNum; ++i) {
            Mbuf *mbuf = nullptr;
            halMbufAllocExStub(1, 0, 0, 0, &mbuf);
            MbufImpl *mbufImpl = (MbufImpl *)mbuf;
            mbufImpl->headMsg.trans_id = count;
            mbufImpl->headMsg.data_label = i + 1;

            std::vector<Mbuf *> tmpDataList;
            ASSERT_EQ(dataAligner.PushAndAlignData(i, mbuf, tmpDataList), HICAID_SUCCESS);
            ASSERT_TRUE(tmpDataList.empty());
        }
    }

    ASSERT_EQ(dataAligner.GetWaitAlignDataSize(), 256);
    std::vector<Mbuf *> overLimitDataList;
    dataAligner.TryTakeExpiredOrOverLimitData(overLimitDataList);
    ASSERT_TRUE(overLimitDataList.empty());


    auto releaseFunc = [](std::vector<Mbuf *> &dataList) {
        for (auto *&mbuf:dataList) {
            if (mbuf != nullptr) {
                halMbufFree(mbuf);
                mbuf = nullptr;
            }
        }
        dataList.clear();
    };
    for (int32_t i = 0; i < queueNum; ++i) {
        Mbuf *mbuf = nullptr;
        halMbufAllocExStub(1, 0, 0, 0, &mbuf);
        MbufImpl *mbufImpl = (MbufImpl *)mbuf;
        mbufImpl->headMsg.trans_id = 128;
        mbufImpl->headMsg.data_label = i + 1;
        std::vector<Mbuf *> tmpDataList;
        ASSERT_EQ(dataAligner.PushAndAlignData(i, mbuf, tmpDataList), HICAID_SUCCESS);
        ASSERT_TRUE(tmpDataList.empty());
    }

    EXPECT_EQ(dataAligner.GetWaitAlignDataSize(), 256 + 2);

    dataAligner.TryTakeExpiredOrOverLimitData(overLimitDataList);
    ASSERT_FALSE(overLimitDataList.empty());
    releaseFunc(overLimitDataList);

    dataAligner.TryTakeExpiredOrOverLimitData(overLimitDataList);
    ASSERT_FALSE(overLimitDataList.empty());
    releaseFunc(overLimitDataList);

    dataAligner.TryTakeExpiredOrOverLimitData(overLimitDataList);
    ASSERT_TRUE(overLimitDataList.empty());
    releaseFunc(overLimitDataList);
    EXPECT_EQ(dataAligner.GetWaitAlignDataSize(), 256);
}

TEST_F(DataAlignerUTest, align_over_limit_drop)
{
    constexpr size_t queueNum = 2;
    DataAligner dataAligner(queueNum, 10, 30 * 1000, true);
    for (int count = 0; count < 5; ++count) {
        for (int32_t i = 0; i < queueNum; ++i) {
            Mbuf *mbuf = nullptr;
            halMbufAllocExStub(1, 0, 0, 0, &mbuf);
            MbufImpl *mbufImpl = (MbufImpl *)mbuf;
            mbufImpl->headMsg.trans_id = count;
            mbufImpl->headMsg.data_label = i + 1;

            std::vector<Mbuf *> tmpDataList;
            ASSERT_EQ(dataAligner.PushAndAlignData(i, mbuf, tmpDataList), HICAID_SUCCESS);
            ASSERT_TRUE(tmpDataList.empty());
        }
    }

    for (int32_t i = 0; i < queueNum; ++i) {
        Mbuf *mbuf = nullptr;
        halMbufAllocExStub(1, 0, 0, 0, &mbuf);
        MbufImpl *mbufImpl = (MbufImpl *)mbuf;
        mbufImpl->headMsg.trans_id = 128;
        mbufImpl->headMsg.data_label = i + 1;
        std::vector<Mbuf *> tmpDataList;
        ASSERT_EQ(dataAligner.PushAndAlignData(i, mbuf, tmpDataList), HICAID_SUCCESS);
        ASSERT_TRUE(tmpDataList.empty());
    }
    EXPECT_EQ(dataAligner.GetWaitAlignDataSize(), 10 + 2);
    std::vector<Mbuf *> overLimitDataList;
    dataAligner.TryTakeExpiredOrOverLimitData(overLimitDataList);
    ASSERT_TRUE(overLimitDataList.empty());
    EXPECT_EQ(dataAligner.GetWaitAlignDataSize(), 10);
}

TEST_F(DataAlignerUTest, align_timeout_drop)
{
    constexpr size_t queueNum = 2;
    DataAligner dataAligner(queueNum, 100, 1000, true);
    for (int count = 0; count < 5; ++count) {
        for (int32_t i = 0; i < queueNum; ++i) {
            Mbuf *mbuf = nullptr;
            halMbufAllocExStub(1, 0, 0, 0, &mbuf);
            MbufImpl *mbufImpl = (MbufImpl *)mbuf;
            mbufImpl->headMsg.trans_id = count;
            mbufImpl->headMsg.data_label = i + 1;

            std::vector<Mbuf *> tmpDataList;
            ASSERT_EQ(dataAligner.PushAndAlignData(i, mbuf, tmpDataList), HICAID_SUCCESS);
            ASSERT_TRUE(tmpDataList.empty());
        }
    }

    EXPECT_EQ(dataAligner.GetWaitAlignDataSize(), 10);
    std::vector<Mbuf *> overLimitDataList;
    dataAligner.TryTakeExpiredOrOverLimitData(overLimitDataList);
    EXPECT_TRUE(overLimitDataList.empty());

    usleep(1200 * 1000UL);

    dataAligner.TryTakeExpiredOrOverLimitData(overLimitDataList);
    EXPECT_TRUE(overLimitDataList.empty());
    // over timeout drop out
    EXPECT_EQ(dataAligner.GetWaitAlignDataSize(), 0);
}

TEST_F(DataAlignerUTest, align_timeout_no_drop)
{
    constexpr size_t queueNum = 2;
    DataAligner dataAligner(queueNum, 100, 1000, false);
    for (int count = 0; count < 5; ++count) {
        for (int32_t repeat = 0; repeat < 2; ++repeat) {
            for (int32_t i = 0; i < queueNum; ++i) {
                Mbuf *mbuf = nullptr;
                halMbufAllocExStub(1, 0, 0, 0, &mbuf);
                MbufImpl *mbufImpl = (MbufImpl *)mbuf;
                mbufImpl->headMsg.trans_id = count;
                mbufImpl->headMsg.data_label = i + 1;

                std::vector<Mbuf *> tmpDataList;
                ASSERT_EQ(dataAligner.PushAndAlignData(i, mbuf, tmpDataList), HICAID_SUCCESS);
                ASSERT_TRUE(tmpDataList.empty());
            }
        }
    }

    EXPECT_EQ(dataAligner.GetWaitAlignDataSize(), 10);
    std::vector<Mbuf *> overLimitDataList;
    dataAligner.TryTakeExpiredOrOverLimitData(overLimitDataList);
    EXPECT_TRUE(overLimitDataList.empty());

    auto releaseFunc = [](std::vector<Mbuf *> &dataList) {
        for (auto *&mbuf:dataList) {
            if (mbuf != nullptr) {
                halMbufFree(mbuf);
                mbuf = nullptr;
            }
        }
        dataList.clear();
    };

    usleep(1200 * 1000UL);

    dataAligner.TryTakeExpiredOrOverLimitData(overLimitDataList);
    EXPECT_FALSE(overLimitDataList.empty());
    releaseFunc(overLimitDataList);
    // over timeout drop out, but not take over
    EXPECT_EQ(dataAligner.GetWaitAlignDataSize(), 10);

    dataAligner.TryTakeExpiredOrOverLimitData(overLimitDataList);
    EXPECT_FALSE(overLimitDataList.empty());
    releaseFunc(overLimitDataList);
    // over timeout drop out, and take over
    EXPECT_EQ(dataAligner.GetWaitAlignDataSize(), 9);
    dataAligner.Reset();
    EXPECT_EQ(dataAligner.GetWaitAlignDataSize(), 0);
    EXPECT_EQ(dataAligner.SelectNextIndex(), 0);
}

TEST_F(DataAlignerUTest, add_exception_trandId)
{
    constexpr size_t queueNum = 3;
    std::vector<std::queue<Mbuf *>> queueList;
    queueList.resize(queueNum);
    std::vector<Mbuf *> alignedList;
    ScopeGuard guard([&queueList, &alignedList]() {
        for (auto &que : queueList) {
            while (!que.empty()) {
                halMbufFree(que.front());
                que.pop();
            }
        }
        for (auto *&mbuf:alignedList) {
            if (mbuf != nullptr) {
                halMbufFree(mbuf);
                mbuf = nullptr;
            }
        }
    });

    DataAligner dataAligner(queueNum, 100, 30 * 1000, false);
    /*
     * queue transid as follow
     *  q1  q2  q3
     *  1   0   0
     *  2   0   0
     *  3   3   3
     *  4   4   4
     *  0   1   1
     *  0   2   2
     */
    for (int32_t i = 0; i < 2; ++i) {
        for (int32_t j = 0; j < queueNum; ++j) {
            Mbuf *mbuf = nullptr;
            halMbufAllocExStub(1, 0, 0, 0, &mbuf);
            MbufImpl *mbufImpl = (MbufImpl *)mbuf;
            if (j == 0) {
                mbufImpl->headMsg.trans_id = i + 1;
            } else {
                mbufImpl->headMsg.trans_id = 0;
            }
            mbufImpl->headMsg.data_label = 0;
            queueList[j].emplace(mbuf);
        }
    }

    for (int32_t i = 0; i < 2; ++i) {
        for (int32_t j = 0; j < queueNum; ++j) {
            Mbuf *mbuf = nullptr;
            halMbufAllocExStub(1, 0, 0, 0, &mbuf);
            MbufImpl *mbufImpl = (MbufImpl *)mbuf;
            mbufImpl->headMsg.trans_id = 3 + i;
            mbufImpl->headMsg.data_label = 0;
            queueList[j].emplace(mbuf);
        }
    }

    for (int32_t i = 0; i < 2; ++i) {
        for (int32_t j = 0; j < queueNum; ++j) {
            Mbuf *mbuf = nullptr;
            halMbufAllocExStub(1, 0, 0, 0, &mbuf);
            MbufImpl *mbufImpl = (MbufImpl *)mbuf;
            if (j != 0) {
                mbufImpl->headMsg.trans_id = i + 1;
            } else {
                mbufImpl->headMsg.trans_id = 0;
            }
            mbufImpl->headMsg.data_label = 0;
            queueList[j].emplace(mbuf);
        }
    }

    size_t maxWaitAlignNum = 0;
    /*
     * read data as follow
     *  q1  q2  q3
     *  1   0   0
     *  2   0   0
     */
    for (int32_t i = 0; i < 6; ++i) {
        size_t idx = dataAligner.SelectNextIndex();
        auto &que = queueList[idx];
        if (que.empty()) {
            break;
        }
        std::vector<Mbuf *> tmpDataList;
        EXPECT_EQ(dataAligner.PushAndAlignData(idx, que.front(), tmpDataList), HICAID_SUCCESS);
        size_t waitNum = dataAligner.GetWaitAlignDataSize();
        if (waitNum > maxWaitAlignNum) {
            maxWaitAlignNum = waitNum;
        }
        alignedList.insert(alignedList.cend(), tmpDataList.begin(), tmpDataList.end());
        que.pop();
    }
    EXPECT_TRUE(alignedList.empty());
    EXPECT_EQ(dataAligner.GetWaitAlignDataSize(), 3);

    dataAligner.AddExceptionTransId(0);
    EXPECT_EQ(dataAligner.GetWaitAlignDataSize(), 2);
    EXPECT_EQ(dataAligner.SelectNextIndex(), 1);
    /*
     * now queue transid as follow
     *  q1  q2  q3
     *  3   3   3
     *  4   4   4
     *  0   1   1
     *  0   2   2
     */
    for (int32_t i = 0; i < 4; ++i) {
        size_t idx = dataAligner.SelectNextIndex();
        auto &que = queueList[idx];
        if (que.empty()) {
            break;
        }
        std::vector<Mbuf *> tmpDataList;
        EXPECT_EQ(dataAligner.PushAndAlignData(idx, que.front(), tmpDataList), HICAID_SUCCESS);
        size_t waitNum = dataAligner.GetWaitAlignDataSize();
        if (waitNum > maxWaitAlignNum) {
            maxWaitAlignNum = waitNum;
        }
        alignedList.insert(alignedList.cend(), tmpDataList.begin(), tmpDataList.end());
        que.pop();
    }
    EXPECT_TRUE(alignedList.empty());
    EXPECT_EQ(dataAligner.GetWaitAlignDataSize(), 4);
    EXPECT_EQ(dataAligner.SelectNextIndex(), 0);

    /*
     * now queue transid as follow
     *  q1  q2  q3
     *  3
     *  4
     *  0   1   1
     *  0   2   2
     */
    for (int32_t i = 0; i < 8; ++i) {
        size_t idx = dataAligner.SelectNextIndex();
        auto &que = queueList[idx];
        if (que.empty()) {
            break;
        }
        std::vector<Mbuf *> tmpDataList;
        EXPECT_EQ(dataAligner.PushAndAlignData(idx, que.front(), tmpDataList), HICAID_SUCCESS);
        size_t waitNum = dataAligner.GetWaitAlignDataSize();
        if (waitNum > maxWaitAlignNum) {
            maxWaitAlignNum = waitNum;
        }
        alignedList.insert(alignedList.cend(), tmpDataList.begin(), tmpDataList.end());
        que.pop();
    }
    EXPECT_EQ(dataAligner.GetWaitAlignDataSize(), 0);
    EXPECT_EQ(alignedList.size(), 4 * queueNum);
    // wait align trans_id is 1 2 3 4.
    EXPECT_EQ(maxWaitAlignNum, 4);
    for (auto &que : queueList) {
        EXPECT_TRUE(que.empty());
    }
    dataAligner.DeleteExceptionTransId(0);
}
}