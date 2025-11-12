/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include "gtest/gtest.h"
#include "securec.h"
#include "ascend_hal.h"
#include "flow_func/mbuf_flow_msg.h"

#define private public

#include "flow_func/flow_func_statistic.h"

#undef private

#include "mockcpp/mockcpp.hpp"
#include "common/data_utils.h"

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
class FlowFuncStatisticUTest : public testing::Test {
protected:
    virtual void SetUp()
    {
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
    }
};

TEST_F(FlowFuncStatisticUTest, test_statistic)
{
    constexpr size_t inputNum = 15;
    constexpr size_t outputNum = 1;
    FlowFuncStatistic funcStat;
    funcStat.Init("TestFlowFunc", inputNum, outputNum);
    ASSERT_EQ(funcStat.statistic_info_.inputs.size(), inputNum);
    ASSERT_EQ(funcStat.statistic_info_.outputs.size(), outputNum);
    funcStat.ExecuteStart();
    funcStat.ExecuteFinish();

    for (size_t inputIdx = 0; inputIdx < inputNum; ++inputIdx) {
        std::vector<int64_t> shape = {15, static_cast<int64_t>(inputIdx) + 1};
        TensorDataType dataType = TensorDataType::DT_INT8;
        std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, {});

        std::vector<int64_t> min_shape = {8, static_cast<int64_t>(inputIdx) + 1};
        TensorDataType minDataType = TensorDataType::DT_INT8;
        std::shared_ptr<MbufFlowMsg> minMbufFlowMsg = MbufFlowMsg::AllocTensorMsg(min_shape, minDataType, 0, {});

        std::vector<int64_t> max_shape = {5, static_cast<int64_t>(inputIdx) + 1};
        TensorDataType maxDataType = TensorDataType::DT_INT32;
        std::shared_ptr<MbufFlowMsg> maxMbufFlowMsg = MbufFlowMsg::AllocTensorMsg(max_shape, maxDataType, 0, {});

        funcStat.RecordInput(inputIdx, mbufFlowMsg);
        funcStat.RecordInput(inputIdx, minMbufFlowMsg);
        funcStat.RecordInput(inputIdx, maxMbufFlowMsg);

        const IOStatisticInfo &inputStatistic = funcStat.statistic_info_.inputs[inputIdx];
        EXPECT_EQ(inputStatistic.min_size, CalcDataSize(min_shape, minDataType));
        EXPECT_EQ(inputStatistic.min_shape, min_shape);
        EXPECT_EQ(inputStatistic.max_size, CalcDataSize(max_shape, maxDataType));
        // max_shape means the shape of max size
        EXPECT_EQ(inputStatistic.max_shape, max_shape);
    }

    for (size_t outputIdx = 0; outputIdx < outputNum; ++outputIdx) {
        std::vector<int64_t> shape = {8, static_cast<int64_t>(outputIdx) + 1};
        TensorDataType dataType = TensorDataType::DT_INT8;
        std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, {});

        funcStat.RecordOutput(outputIdx, mbufFlowMsg);

        const IOStatisticInfo &outputStatistic = funcStat.statistic_info_.outputs[outputIdx];
        EXPECT_EQ(outputStatistic.min_size, CalcDataSize(shape, dataType));
        EXPECT_EQ(outputStatistic.min_shape, shape);
        EXPECT_EQ(outputStatistic.max_size, CalcDataSize(shape, dataType));
        EXPECT_EQ(outputStatistic.max_shape, shape);
    }
    funcStat.DumpMetrics();
}
}