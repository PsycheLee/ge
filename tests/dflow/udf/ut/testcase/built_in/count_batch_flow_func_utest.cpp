/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 *
 * Description: read file from txt file
 */

#include <string>
#include "gtest/gtest.h"
#include "securec.h"
#include "ascend_hal.h"
#include "mockcpp/mockcpp.hpp"
#define private public
#include "built_in/count_batch_flow_func.h"
#include "flow_func/flow_func_timer.h"
#include "flow_func/flow_func_context.h"
#include "model/attr_value_impl.h"
#include "flow_func/mbuf_flow_msg.h"
#undef private
#include "flow_func/flow_func_params.h"
#include "flow_func/flow_func_run_context.h"

using namespace std;
namespace FlowFunc {
namespace {
struct MbufImpl {
    uint32_t mbufSize;
    uint8_t reserveHead[256 - sizeof(MbufHeadMsg)];
    MbufHeadMsg headMsg;
    RuntimeTensorDesc tensorDesc;
    uint8_t data[2048];
};
std::vector<std::shared_ptr<FlowMsg>> output_tensors;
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
    *buf = mbufImpl->data;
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
}  // namespace

class COUNT_BATCH_FLOW_FUNC_UTEST : public testing::Test {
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

std::map<std::string, std::shared_ptr<const AttrValue>> CreateAttrs(int64_t batchSizeValue, int64_t timeoutValue,
    bool paddingFlag, int64_t slideStrideValue, bool hasPaddingAttr = true)
{
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs;
    if (batchSizeValue > 0) {
        ff::udf::AttrValue batchSize;
        batchSize.set_i(batchSizeValue);
        auto batchSizeAttr = std::make_shared<AttrValueImpl>(batchSize);
        attrs["batch_size"] = batchSizeAttr;
    }
    if (timeoutValue >= -1) {
        ff::udf::AttrValue timeout;
        timeout.set_i(timeoutValue);
        auto timeoutAttr = std::make_shared<AttrValueImpl>(timeout);
        attrs["timeout"] = timeoutAttr;
    }
    if (hasPaddingAttr) {
        ff::udf::AttrValue padding;
        padding.set_b(paddingFlag);
        auto paddingAttr = std::make_shared<AttrValueImpl>(padding);
        attrs["padding"] = paddingAttr;
    }
    if (slideStrideValue >= 0) {
        ff::udf::AttrValue slideStride;
        slideStride.set_i(slideStrideValue);
        auto slideStrideAttr = std::make_shared<AttrValueImpl>(slideStride);
        attrs["slide_stride"] = slideStrideAttr;
    }
    return attrs;
}

FlowFuncContext CreateFlowFuncContext(std::map<std::string, std::shared_ptr<const AttrValue>> &attrs)
{
    uint32_t inputNum = 1;
    uint32_t outputNum = 1;
    std::shared_ptr<FlowFuncParams> flowFuncParam(
        new(std::nothrow) FlowFuncParams("CountBatch", inputNum, outputNum, 0, 0));
    flowFuncParam->SetAttrMap(attrs);
    std::shared_ptr<FlowFuncRunContext> flowFuncRunContext(
        new (std::nothrow) FlowFuncRunContext(0, flowFuncParam, nullptr));
    FlowFuncContext flowFuncContext(flowFuncParam, flowFuncRunContext);
    return flowFuncContext;
}

TEST_F(COUNT_BATCH_FLOW_FUNC_UTEST, init_success)
{
    int64_t batchSize = 5;
    int64_t timeout = 0;
    int64_t slideStride = 2;
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs = CreateAttrs(batchSize, 0, false, slideStride);
    FlowFuncContext flowFuncContext = CreateFlowFuncContext(attrs);
    CountBatchFlowFunc countBatch;
    countBatch.SetContext(&flowFuncContext);
    EXPECT_EQ(countBatch.Init(), FLOW_FUNC_SUCCESS);
    EXPECT_EQ(countBatch.batch_size_, batchSize);
    EXPECT_EQ(countBatch.timeout_, timeout);
    EXPECT_EQ(countBatch.padding_, false);
    EXPECT_EQ(countBatch.slide_stride_, slideStride);
}

TEST_F(COUNT_BATCH_FLOW_FUNC_UTEST, get_attr_failed)
{
    CountBatchFlowFunc countBatch;
    // empty attr
    std::map<std::string, std::shared_ptr<const AttrValue>> emptyAttr;
    FlowFuncContext flowFuncContext = CreateFlowFuncContext(emptyAttr);
    countBatch.SetContext(&flowFuncContext);
    EXPECT_EQ(countBatch.Init(), FLOW_FUNC_ERR_ATTR_NOT_EXITS);
    // no batch size attr
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs1 = CreateAttrs(0, -1, false, 2);
    FlowFuncContext flowFuncContext1 = CreateFlowFuncContext(attrs1);
    countBatch.SetContext(&flowFuncContext1);
    EXPECT_NE(countBatch.Init(), FLOW_FUNC_SUCCESS);
    // no timeout attr
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs2 = CreateAttrs(5, -2, false, 2);
    FlowFuncContext flowFuncContext2 = CreateFlowFuncContext(attrs2);
    countBatch.SetContext(&flowFuncContext2);
    EXPECT_NE(countBatch.Init(), FLOW_FUNC_SUCCESS);
    // invalid timeout
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs3 = CreateAttrs(5, -1, false, 2);
    FlowFuncContext flowFuncContext3 = CreateFlowFuncContext(attrs3);
    countBatch.SetContext(&flowFuncContext3);
    EXPECT_NE(countBatch.Init(), FLOW_FUNC_SUCCESS);
    // no padding attr
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs4 = CreateAttrs(5, 3, false, 2, false);
    FlowFuncContext flowFuncContext4 = CreateFlowFuncContext(attrs4);
    countBatch.SetContext(&flowFuncContext4);
    EXPECT_NE(countBatch.Init(), FLOW_FUNC_SUCCESS);
    // no slide_stride attr
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs5 = CreateAttrs(5, 3, false, -1);
    FlowFuncContext flowFuncContext5 = CreateFlowFuncContext(attrs5);
    countBatch.SetContext(&flowFuncContext5);
    EXPECT_NE(countBatch.Init(), FLOW_FUNC_SUCCESS);
}

TEST_F(COUNT_BATCH_FLOW_FUNC_UTEST, proc_input_empty)
{
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs = CreateAttrs(5, 0, false, 2);
    FlowFuncContext flowFuncContext = CreateFlowFuncContext(attrs);
    CountBatchFlowFunc countBatch;
    countBatch.SetContext(&flowFuncContext);
    EXPECT_EQ(countBatch.Init(), FLOW_FUNC_SUCCESS);
    std::vector<std::shared_ptr<FlowMsg>> inputMsgs;
    EXPECT_EQ(countBatch.Proc(inputMsgs), FLOW_FUNC_SUCCESS);
    inputMsgs.resize(1);
    EXPECT_EQ(countBatch.Proc(inputMsgs), FLOW_FUNC_SUCCESS);
    TensorDataType dataType = TensorDataType::DT_UINT32;
    vector<int64_t> shape = {3, 2};
    MbufHead mbufHead;
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocTensorMsg({0}, dataType, 0, mbufHead, true);
    std::vector<std::shared_ptr<FlowMsg>> inputMsgs2;
    inputMsgs2.emplace_back(mbufFlowMsg);
    EXPECT_EQ(countBatch.Proc(inputMsgs2), FLOW_FUNC_SUCCESS);
}

TEST_F(COUNT_BATCH_FLOW_FUNC_UTEST, proc_input_error_code)
{
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs = CreateAttrs(5, 0, false, 2);
    FlowFuncContext flowFuncContext = CreateFlowFuncContext(attrs);
    CountBatchFlowFunc countBatch;
    countBatch.SetContext(&flowFuncContext);
    EXPECT_EQ(countBatch.Init(), FLOW_FUNC_SUCCESS);
    std::vector<std::shared_ptr<FlowMsg>> inputMsgs;
    std::shared_ptr<MbufFlowMsg> inputMsg = std::make_shared<MbufFlowMsg>(nullptr);
    MbufHeadMsg headMsg;
    headMsg.ret_code = -1;
    inputMsg->head_msg_ = &headMsg;
    inputMsgs.emplace_back(inputMsg);
    EXPECT_EQ(countBatch.Proc(inputMsgs), FLOW_FUNC_SUCCESS);
}

TEST_F(COUNT_BATCH_FLOW_FUNC_UTEST, proc_input_tensor_shape_error)
{
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs = CreateAttrs(5, 0, false, 0);
    FlowFuncContext flowFuncContext = CreateFlowFuncContext(attrs);
    CountBatchFlowFunc countBatch;
    countBatch.SetContext(&flowFuncContext);
    EXPECT_EQ(countBatch.Init(), FLOW_FUNC_SUCCESS);
    std::vector<std::shared_ptr<FlowMsg>> inputMsgs;
    TensorDataType dataType = TensorDataType::DT_UINT32;
    vector<int64_t> shape = {3, 2};
    MbufHead mbufHead;
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg1 = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, mbufHead);
    inputMsgs.emplace_back(mbufFlowMsg1);
    EXPECT_EQ(countBatch.Proc(inputMsgs), FLOW_FUNC_SUCCESS);
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg2 = MbufFlowMsg::AllocTensorMsg({2, 3, 4}, dataType, 0, mbufHead);
    inputMsgs.clear();
    inputMsgs.emplace_back(mbufFlowMsg2);
    EXPECT_EQ(countBatch.Proc(inputMsgs), FLOW_FUNC_SUCCESS);
    inputMsgs.clear();
    inputMsgs.emplace_back(mbufFlowMsg1);
    EXPECT_EQ(countBatch.Proc(inputMsgs), FLOW_FUNC_SUCCESS);
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg3 = MbufFlowMsg::AllocTensorMsg({2, 3}, dataType, 0, mbufHead);
    inputMsgs.clear();
    inputMsgs.emplace_back(mbufFlowMsg3);
    EXPECT_EQ(countBatch.Proc(inputMsgs), FLOW_FUNC_SUCCESS);
}

TEST_F(COUNT_BATCH_FLOW_FUNC_UTEST, proc_input_tensor_dType_error)
{
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs = CreateAttrs(5, 0, false, 0);
    FlowFuncContext flowFuncContext = CreateFlowFuncContext(attrs);
    CountBatchFlowFunc countBatch;
    countBatch.SetContext(&flowFuncContext);
    EXPECT_EQ(countBatch.Init(), FLOW_FUNC_SUCCESS);
    std::vector<std::shared_ptr<FlowMsg>> inputMsgs;
    TensorDataType dataType = TensorDataType::DT_UINT32;
    TensorDataType dataType2 = TensorDataType::DT_FLOAT;
    vector<int64_t> shape = {3, 2};
    MbufHead mbufHead;
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg1 = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, mbufHead);
    inputMsgs.emplace_back(mbufFlowMsg1);
    EXPECT_EQ(countBatch.Proc(inputMsgs), FLOW_FUNC_SUCCESS);
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg2 = MbufFlowMsg::AllocTensorMsg({3, 2}, dataType2, 0, mbufHead);
    inputMsgs.clear();
    inputMsgs.emplace_back(mbufFlowMsg2);
    EXPECT_EQ(countBatch.Proc(inputMsgs), FLOW_FUNC_SUCCESS);
}

TEST_F(COUNT_BATCH_FLOW_FUNC_UTEST, proc_input_size_error)
{
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs = CreateAttrs(5, 0, false, 0);
    FlowFuncContext flowFuncContext = CreateFlowFuncContext(attrs);
    CountBatchFlowFunc countBatch;
    countBatch.SetContext(&flowFuncContext);
    EXPECT_EQ(countBatch.Init(), FLOW_FUNC_SUCCESS);
    std::vector<std::shared_ptr<FlowMsg>> inputMsgs;
    TensorDataType dataType = TensorDataType::DT_UINT32;
    vector<int64_t> shape = {3, 2};
    MbufHead mbufHead;
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, mbufHead);
    inputMsgs.emplace_back(mbufFlowMsg);
    EXPECT_EQ(countBatch.Proc(inputMsgs), FLOW_FUNC_SUCCESS);
    inputMsgs.emplace_back(mbufFlowMsg);
    inputMsgs.emplace_back(mbufFlowMsg);
    EXPECT_EQ(countBatch.Proc(inputMsgs), FLOW_FUNC_SUCCESS);
}

TEST_F(COUNT_BATCH_FLOW_FUNC_UTEST, proc_only_batchsize)
{
    int64_t batchSize = 3;
    int64_t timeout = 0;
    int64_t slideStride = 0;
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs = CreateAttrs(batchSize, timeout, false, slideStride);
    FlowFuncContext flowFuncContext = CreateFlowFuncContext(attrs);
    CountBatchFlowFunc countBatch;
    countBatch.SetContext(&flowFuncContext);
    EXPECT_EQ(countBatch.Init(), FLOW_FUNC_SUCCESS);
    std::vector<std::shared_ptr<FlowMsg>> inputMsgs;
    TensorDataType dataType = TensorDataType::DT_UINT32;
    vector<int64_t> shape = {3, 2};
    MbufHead mbufHead;
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, mbufHead);
    inputMsgs.emplace_back(mbufFlowMsg);

    std::vector<int64_t> expert_shape = {batchSize, 3, 2};
    MOCKER_CPP_VIRTUAL(flowFuncContext, &FlowFuncContext::SetOutput,
        int32_t(FlowFuncContext::*)(uint32_t, std::shared_ptr<FlowMsg>)).stubs().will(returnValue(FLOW_FUNC_SUCCESS));
    for (uint32_t i = 0; i < batchSize; i++) {
        EXPECT_EQ(countBatch.Proc(inputMsgs), FLOW_FUNC_SUCCESS);
        if (i != batchSize - 1) {
            EXPECT_EQ(countBatch.batch_flow_msg_[0].size(), i + 1);
        } else {
            EXPECT_EQ(countBatch.batch_flow_msg_[0].size(), 0);
        }
    }
}

TEST_F(COUNT_BATCH_FLOW_FUNC_UTEST, proc_batchsize_slide_stride)
{
    int64_t batchSize = 3;
    int64_t timeout = 0;
    int64_t slideStride = 1;
    vector<int64_t> shape = {3, 2};
    MbufHead mbufHead;
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs = CreateAttrs(batchSize, timeout, false, slideStride);
    FlowFuncContext flowFuncContext = CreateFlowFuncContext(attrs);
    CountBatchFlowFunc countBatch;
    countBatch.SetContext(&flowFuncContext);
    EXPECT_EQ(countBatch.Init(), FLOW_FUNC_SUCCESS);
    std::vector<std::shared_ptr<FlowMsg>> inputMsgs;
    TensorDataType dataType = TensorDataType::DT_UINT32;
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, mbufHead);
    inputMsgs.emplace_back(mbufFlowMsg);
    std::vector<int64_t> expert_shape = {batchSize, 3, 2};
    MOCKER_CPP_VIRTUAL(flowFuncContext, &FlowFuncContext::SetOutput,
        int32_t(FlowFuncContext::*)(uint32_t, std::shared_ptr<FlowMsg>)).stubs().will(returnValue(FLOW_FUNC_SUCCESS));
    for (uint32_t i = 0; i < batchSize * 2; ++i) {
        EXPECT_EQ(countBatch.Proc(inputMsgs), FLOW_FUNC_SUCCESS);
        if (i < batchSize - 1) {
            EXPECT_EQ(countBatch.batch_flow_msg_[0].size(), i + 1);
        } else {
            EXPECT_EQ(countBatch.batch_flow_msg_[0].size(), 2);
        }
    }
}

TEST_F(COUNT_BATCH_FLOW_FUNC_UTEST, set_output_failed)
{
    int64_t batchSize = 5;
    int64_t timeout = 900;
    int64_t slideStride = 2;
    vector<int64_t> shape = {3, 2};
    MbufHead mbufHead;
    int data_num = 6;
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs = CreateAttrs(batchSize, timeout, true, slideStride);
    FlowFuncContext flowFuncContext = CreateFlowFuncContext(attrs);
    CountBatchFlowFunc countBatch;
    countBatch.SetContext(&flowFuncContext);
    EXPECT_EQ(countBatch.Init(), FLOW_FUNC_SUCCESS);
    std::vector<std::shared_ptr<FlowMsg>> inputMsgs;
    TensorDataType dataType = TensorDataType::DT_UINT32;
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, mbufHead);
    inputMsgs.emplace_back(mbufFlowMsg);

    MOCKER_CPP_VIRTUAL(flowFuncContext, &FlowFuncContext::SetOutput,
        int32_t(FlowFuncContext::*)(uint32_t, std::shared_ptr<FlowMsg>)).stubs().will(returnValue(FLOW_FUNC_FAILED));
    for (uint32_t i = 0; i < batchSize + 2; ++i) {
        EXPECT_EQ(countBatch.Proc(inputMsgs), FLOW_FUNC_SUCCESS);
    }
    countBatch.start_time_ = 0UL;
    TimerInfo *timerInfo = (TimerInfo *)(countBatch.timer_handle_);
    timerInfo->timer_callback();
    sleep(1);
    timerInfo->timer_callback();
    sleep(1);
    timerInfo->timer_callback();
}

TEST_F(COUNT_BATCH_FLOW_FUNC_UTEST, proc_batchsize_timeout)
{
    int64_t batchSize = 5;
    int64_t timeout = 900;
    int64_t slideStride = 2;
    vector<int64_t> shape = {3, 2};
    MbufHead mbufHead;
    int data_num = 6;
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs = CreateAttrs(batchSize, timeout, true, slideStride);
    FlowFuncContext flowFuncContext = CreateFlowFuncContext(attrs);
    CountBatchFlowFunc countBatch;
    countBatch.SetContext(&flowFuncContext);
    EXPECT_EQ(countBatch.Init(), FLOW_FUNC_SUCCESS);
    std::vector<std::shared_ptr<FlowMsg>> inputMsgs;
    TensorDataType dataType = TensorDataType::DT_UINT32;
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, mbufHead);
    inputMsgs.emplace_back(mbufFlowMsg);

    MOCKER_CPP_VIRTUAL(flowFuncContext, &FlowFuncContext::SetOutput,
        int32_t(FlowFuncContext::*)(uint32_t, std::shared_ptr<FlowMsg>)).stubs().will(returnValue(FLOW_FUNC_SUCCESS));
    for (uint32_t i = 0; i < batchSize + 2; ++i) {
        EXPECT_EQ(countBatch.Proc(inputMsgs), FLOW_FUNC_SUCCESS);
    }
    countBatch.start_time_ = 0UL;
    TimerInfo *timerInfo = (TimerInfo *)(countBatch.timer_handle_);
    timerInfo->timer_callback();
    sleep(1);
    timerInfo->timer_callback();
    sleep(1);
    timerInfo->timer_callback();
}
}  // namespace FlowFunc