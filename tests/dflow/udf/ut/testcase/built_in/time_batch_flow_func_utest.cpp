/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include "gtest/gtest.h"
#include "gtest/gtest.h"
#include "securec.h"
#include "ascend_hal.h"
#include "mockcpp/mockcpp.hpp"
#define private public
#include "built_in/time_batch_flow_func.h"
#include "flow_func/flow_func_context.h"
#include "model/attr_value_impl.h"
#include "flow_func/mbuf_flow_msg.h"
#undef private
#include "flow_func/flow_func_params.h"
#include "flow_func/flow_func_run_context.h"

namespace FlowFunc {
namespace {
struct MbufImpl {
    uint32_t mbufSize;
    uint8_t reserveHead[256 - sizeof(MbufHeadMsg)];
    MbufHeadMsg headMsg;
    RuntimeTensorDesc tensorDesc;
    uint8_t data[2048];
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

class TimeBatchFlowFuncUTest : public testing::Test {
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

std::map<std::string, std::shared_ptr<const AttrValue>> CreateAttrs(int64_t windowValue,
    int64_t batchDimValue, bool dropRemainderValue)
{
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs;
    ff::udf::AttrValue window;
    window.set_i(windowValue);
    auto windowAttr = std::make_shared<AttrValueImpl>(window);
    attrs["window"] = windowAttr;
    ff::udf::AttrValue batchDim;
    batchDim.set_i(batchDimValue);
    auto batchDimAttr = std::make_shared<AttrValueImpl>(batchDim);
    attrs["batch_dim"] = batchDimAttr;
    ff::udf::AttrValue dropRemainder;
    dropRemainder.set_b(dropRemainderValue);
    auto dropRemainderAttr = std::make_shared<AttrValueImpl>(dropRemainder);
    attrs["drop_remainder"] = dropRemainderAttr;
    return attrs;
}

FlowFuncContext CreateTimeBatchFlowFuncContext(std::map<std::string, std::shared_ptr<const AttrValue>> &attrs)
{
    std::shared_ptr<FlowFuncParams> flowFuncParam(new (std::nothrow) FlowFuncParams("TimeBatch", 2, 2, 0, 0));
    flowFuncParam->SetAttrMap(attrs);
    std::shared_ptr<FlowFuncRunContext> flowFuncRunContext(
        new (std::nothrow) FlowFuncRunContext(0, flowFuncParam, nullptr));
    FlowFuncContext flowFuncContext(flowFuncParam, flowFuncRunContext);
    return flowFuncContext;
}

TEST_F(TimeBatchFlowFuncUTest, init_success)
{
    TimeBatchFlowFunc timeBatch;
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs = CreateAttrs(1, 1, true);
    FlowFuncContext flowFuncContext = CreateTimeBatchFlowFuncContext(attrs);
    timeBatch.SetContext(&flowFuncContext);
    EXPECT_EQ(timeBatch.Init(), FLOW_FUNC_SUCCESS);
    EXPECT_EQ(timeBatch.window_, 1);
    EXPECT_EQ(timeBatch.batch_dim_, 1);
    EXPECT_EQ(timeBatch.drop_remainder_, true);
    EXPECT_EQ(timeBatch.input_cache_.size(), 0);
    EXPECT_EQ(timeBatch.start_time_, 0U);
    EXPECT_EQ(timeBatch.end_time_, 0U);
    EXPECT_EQ(timeBatch.is_time_batch_ok_, false);
    EXPECT_EQ(timeBatch.published_out_num_, 0U);
    EXPECT_EQ(timeBatch.output_num_, flowFuncContext.GetOutputNum());
}

TEST_F(TimeBatchFlowFuncUTest, init_get_attr_window_failed)
{
    TimeBatchFlowFunc timeBatch;
    std::map<std::string, std::shared_ptr<const AttrValue>> emptyAttr;
    FlowFuncContext flowFuncContext = CreateTimeBatchFlowFuncContext(emptyAttr);
    timeBatch.SetContext(&flowFuncContext);
    EXPECT_EQ(timeBatch.Init(), FLOW_FUNC_ERR_ATTR_NOT_EXITS);
}

TEST_F(TimeBatchFlowFuncUTest, init_attr_window_value_invalid_failed)
{
    TimeBatchFlowFunc timeBatch;
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs;
    ff::udf::AttrValue window;
    window.set_i(-3);
    auto windowAttr = std::make_shared<AttrValueImpl>(window);
    attrs["window"] = windowAttr;
    FlowFuncContext flowFuncContext = CreateTimeBatchFlowFuncContext(attrs);
    timeBatch.SetContext(&flowFuncContext);
    EXPECT_EQ(timeBatch.Init(), FLOW_FUNC_ERR_PARAM_INVALID);
}

TEST_F(TimeBatchFlowFuncUTest, init_get_attr_batch_dim_failed)
{
    TimeBatchFlowFunc timeBatch;
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs;
    ff::udf::AttrValue window;
    window.set_i(-1);
    auto windowAttr = std::make_shared<AttrValueImpl>(window);
    attrs["window"] = windowAttr;
    FlowFuncContext flowFuncContext = CreateTimeBatchFlowFuncContext(attrs);
    timeBatch.SetContext(&flowFuncContext);
    EXPECT_EQ(timeBatch.Init(), FLOW_FUNC_ERR_ATTR_NOT_EXITS);
}

TEST_F(TimeBatchFlowFuncUTest, init_attr_batch_dim_value_invalid_failed)
{
    TimeBatchFlowFunc timeBatch;
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs;
    ff::udf::AttrValue window;
    window.set_i(1);
    auto windowAttr = std::make_shared<AttrValueImpl>(window);
    attrs["window"] = windowAttr;
    ff::udf::AttrValue batchDim;
    batchDim.set_i(-2);
    auto batchDimAttr = std::make_shared<AttrValueImpl>(batchDim);
    attrs["batch_dim"] = batchDimAttr;
    FlowFuncContext flowFuncContext = CreateTimeBatchFlowFuncContext(attrs);
    timeBatch.SetContext(&flowFuncContext);
    EXPECT_EQ(timeBatch.Init(), FLOW_FUNC_ERR_PARAM_INVALID);
}

TEST_F(TimeBatchFlowFuncUTest, init_get_attr_drop_remainder_failed)
{
    TimeBatchFlowFunc timeBatch;
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs;
    ff::udf::AttrValue window;
    window.set_i(1);
    auto windowAttr = std::make_shared<AttrValueImpl>(window);
    attrs["window"] = windowAttr;
    ff::udf::AttrValue batchDim;
    batchDim.set_i(-1);
    auto batchDimAttr = std::make_shared<AttrValueImpl>(batchDim);
    attrs["batch_dim"] = batchDimAttr;
    FlowFuncContext flowFuncContext = CreateTimeBatchFlowFuncContext(attrs);
    timeBatch.SetContext(&flowFuncContext);
    EXPECT_EQ(timeBatch.Init(), FLOW_FUNC_ERR_ATTR_NOT_EXITS);
}

TEST_F(TimeBatchFlowFuncUTest, init_output_num_invalid)
{
    TimeBatchFlowFunc timeBatch;
    uint32_t outputNum = 0;
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs = CreateAttrs(1, 1, true);
    std::shared_ptr<FlowFuncParams> flowFuncParam(new(std::nothrow) FlowFuncParams("TimeBatch", 1, outputNum, 0, 0));
    flowFuncParam->SetAttrMap(attrs);
    std::shared_ptr<FlowFuncRunContext> flowFuncRunContext(
        new (std::nothrow) FlowFuncRunContext(0, flowFuncParam, nullptr));
    FlowFuncContext flowFuncContext(flowFuncParam, flowFuncRunContext);

    timeBatch.SetContext(&flowFuncContext);
    EXPECT_EQ(timeBatch.Init(), FLOW_FUNC_ERR_PARAM_INVALID);
}

TEST_F(TimeBatchFlowFuncUTest, proc_input_empty)
{
    TimeBatchFlowFunc timeBatch;
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs = CreateAttrs(1, 1, true);
    FlowFuncContext flowFuncContext = CreateTimeBatchFlowFuncContext(attrs);
    timeBatch.SetContext(&flowFuncContext);
    EXPECT_EQ(timeBatch.Init(), FLOW_FUNC_SUCCESS);
    std::vector<std::shared_ptr<FlowMsg>> inputMsgs;
    MOCKER_CPP_VIRTUAL(flowFuncContext, &FlowFuncContext::SetOutput,
        int32_t(FlowFuncContext::*)(uint32_t, std::shared_ptr<FlowMsg>)).stubs().will(returnValue(FLOW_FUNC_SUCCESS));
    EXPECT_EQ(timeBatch.Proc(inputMsgs), FLOW_FUNC_SUCCESS);
}

TEST_F(TimeBatchFlowFuncUTest, proc_input_error)
{
    TimeBatchFlowFunc timeBatch;
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs = CreateAttrs(1, 1, true);
    FlowFuncContext flowFuncContext = CreateTimeBatchFlowFuncContext(attrs);
    timeBatch.SetContext(&flowFuncContext);
    EXPECT_EQ(timeBatch.Init(), FLOW_FUNC_SUCCESS);
    std::vector<std::shared_ptr<FlowMsg>> inputMsgs;
    std::shared_ptr<MbufFlowMsg> inputMsg = std::make_shared<MbufFlowMsg>(nullptr);
    MbufHeadMsg headMsg;
    headMsg.ret_code = -1;
    inputMsg->head_msg_ = &headMsg;
    inputMsgs.emplace_back(inputMsg);
    MOCKER_CPP_VIRTUAL(flowFuncContext, &FlowFuncContext::SetOutput,
        int32_t(FlowFuncContext::*)(uint32_t, std::shared_ptr<FlowMsg>)).stubs().will(returnValue(FLOW_FUNC_SUCCESS));
    EXPECT_EQ(timeBatch.Proc(inputMsgs), FLOW_FUNC_SUCCESS);
}

TEST_F(TimeBatchFlowFuncUTest, proc_input_nullptr)
{
    TimeBatchFlowFunc timeBatch;
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs = CreateAttrs(1, 1, true);
    FlowFuncContext flowFuncContext = CreateTimeBatchFlowFuncContext(attrs);
    timeBatch.SetContext(&flowFuncContext);
    EXPECT_EQ(timeBatch.Init(), FLOW_FUNC_SUCCESS);
    std::vector<std::shared_ptr<FlowMsg>> inputMsgs;
    inputMsgs.emplace_back(nullptr);
    MOCKER_CPP_VIRTUAL(flowFuncContext, &FlowFuncContext::SetOutput,
        int32_t(FlowFuncContext::*)(uint32_t, std::shared_ptr<FlowMsg>)).stubs().will(returnValue(FLOW_FUNC_SUCCESS));
    EXPECT_EQ(timeBatch.Proc(inputMsgs), FLOW_FUNC_SUCCESS);
}

TEST_F(TimeBatchFlowFuncUTest, proc_all_input_tensor_null_eos)
{
    TimeBatchFlowFunc timeBatch;
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs = CreateAttrs(1, 1, true);
    FlowFuncContext flowFuncContext = CreateTimeBatchFlowFuncContext(attrs);
    timeBatch.SetContext(&flowFuncContext);
    EXPECT_EQ(timeBatch.Init(), FLOW_FUNC_SUCCESS);
    std::vector<std::shared_ptr<FlowMsg>> inputMsgs;
    std::shared_ptr<MbufFlowMsg> inputMsg = std::make_shared<MbufFlowMsg>(nullptr);
    MbufHeadMsg headMsg{0};
    headMsg.flags = static_cast<uint32_t>(FlowFlag::FLOW_FLAG_EOS);
    inputMsg->head_msg_ = &headMsg;
    inputMsgs.emplace_back(inputMsg);
    MOCKER_CPP_VIRTUAL(flowFuncContext, &FlowFuncContext::SetOutput,
        int32_t(FlowFuncContext::*)(uint32_t, std::shared_ptr<FlowMsg>)).stubs().will(returnValue(FLOW_FUNC_SUCCESS));
    EXPECT_EQ(timeBatch.Proc(inputMsgs), FLOW_FUNC_SUCCESS);
}

TEST_F(TimeBatchFlowFuncUTest, proc_all_input_tensor_null_eos_publish_empty_output_error)
{
    TimeBatchFlowFunc timeBatch;
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs = CreateAttrs(1, 1, true);
    FlowFuncContext flowFuncContext = CreateTimeBatchFlowFuncContext(attrs);
    timeBatch.SetContext(&flowFuncContext);
    EXPECT_EQ(timeBatch.Init(), FLOW_FUNC_SUCCESS);
    std::vector<std::shared_ptr<FlowMsg>> inputMsgs;
    std::shared_ptr<MbufFlowMsg> inputMsg = std::make_shared<MbufFlowMsg>(nullptr);
    MbufHeadMsg headMsg{0};
    headMsg.flags = static_cast<uint32_t>(FlowFlag::FLOW_FLAG_EOS);
    inputMsg->head_msg_ = &headMsg;
    inputMsgs.emplace_back(inputMsg);
    MOCKER_CPP_VIRTUAL(flowFuncContext, &FlowFuncContext::SetOutput,
        int32_t(FlowFuncContext::*)(uint32_t, std::shared_ptr<FlowMsg>)).stubs().will(returnValue(FLOW_FUNC_FAILED));
    EXPECT_EQ(timeBatch.Proc(inputMsgs), FLOW_FUNC_FAILED);
}

TEST_F(TimeBatchFlowFuncUTest, proc_one_input_tensor_null)
{
    TimeBatchFlowFunc timeBatch;
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs = CreateAttrs(1, 1, true);
    FlowFuncContext flowFuncContext = CreateTimeBatchFlowFuncContext(attrs);
    timeBatch.SetContext(&flowFuncContext);
    EXPECT_EQ(timeBatch.Init(), FLOW_FUNC_SUCCESS);
    std::vector<std::shared_ptr<FlowMsg>> inputMsgs;
    std::shared_ptr<MbufFlowMsg> inputMsg = std::make_shared<MbufFlowMsg>(nullptr);
    MbufHeadMsg headMsg{0};
    inputMsg->head_msg_ = &headMsg;
    inputMsgs.emplace_back(inputMsg);
    std::vector<int64_t> shape = {1, 2, 3};
    TensorDataType dataType = TensorDataType::DT_INT32;
    MbufHead mbufHead;
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, mbufHead);
    inputMsgs.emplace_back(mbufFlowMsg);
    MOCKER_CPP_VIRTUAL(flowFuncContext, &FlowFuncContext::SetOutput,
        int32_t(FlowFuncContext::*)(uint32_t, std::shared_ptr<FlowMsg>)).stubs().will(returnValue(FLOW_FUNC_SUCCESS));
    EXPECT_EQ(timeBatch.Proc(inputMsgs), FLOW_FUNC_SUCCESS);
}

TEST_F(TimeBatchFlowFuncUTest, proc_success_no_output)
{
    TimeBatchFlowFunc timeBatch;
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs = CreateAttrs(1, 1, true);
    FlowFuncContext flowFuncContext = CreateTimeBatchFlowFuncContext(attrs);
    timeBatch.SetContext(&flowFuncContext);
    EXPECT_EQ(timeBatch.Init(), FLOW_FUNC_SUCCESS);
    std::vector<std::shared_ptr<FlowMsg>> inputMsgs;
    std::vector<int64_t> shape = {1, 2, 3};
    TensorDataType dataType = TensorDataType::DT_INT32;
    MbufHead mbufHead;
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, mbufHead);
    inputMsgs.emplace_back(mbufFlowMsg);
    inputMsgs.emplace_back(mbufFlowMsg);
    EXPECT_EQ(timeBatch.Proc(inputMsgs), FLOW_FUNC_SUCCESS);
    EXPECT_EQ(timeBatch.input_cache_.size(), 2);
}

TEST_F(TimeBatchFlowFuncUTest, proc_success_has_output)
{
    TimeBatchFlowFunc timeBatch;
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs = CreateAttrs(1, 1, false);
    FlowFuncContext flowFuncContext = CreateTimeBatchFlowFuncContext(attrs);
    timeBatch.SetContext(&flowFuncContext);
    EXPECT_EQ(timeBatch.Init(), FLOW_FUNC_SUCCESS);
    std::vector<std::shared_ptr<FlowMsg>> inputMsgs;
    std::vector<int64_t> shape = {1, 2, 3};
    TensorDataType dataType = TensorDataType::DT_INT32;
    MbufHead mbufHead;
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, mbufHead);
    inputMsgs.emplace_back(mbufFlowMsg);
    inputMsgs.emplace_back(mbufFlowMsg);
    EXPECT_EQ(timeBatch.Proc(inputMsgs), FLOW_FUNC_SUCCESS);
    EXPECT_EQ(timeBatch.input_cache_.size(), 2);
    std::vector<std::shared_ptr<FlowMsg>> inputMsgs2;
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg2 = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, mbufHead);
    mbufFlowMsg2->SetFlowFlags(1);
    inputMsgs2.emplace_back(mbufFlowMsg2);
    inputMsgs2.emplace_back(mbufFlowMsg2);
    MOCKER_CPP_VIRTUAL(flowFuncContext, &FlowFuncContext::SetOutput,
        int32_t(FlowFuncContext::*)(uint32_t, std::shared_ptr<FlowMsg>)).stubs().will(returnValue(FLOW_FUNC_SUCCESS));
    EXPECT_EQ(timeBatch.Proc(inputMsgs2), FLOW_FUNC_SUCCESS);
    EXPECT_EQ(timeBatch.input_cache_.size(), 0);
}

TEST_F(TimeBatchFlowFuncUTest, proc_success_has_output_default_attr)
{
    TimeBatchFlowFunc timeBatch;
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs = CreateAttrs(1, -1, false);
    FlowFuncContext flowFuncContext = CreateTimeBatchFlowFuncContext(attrs);
    timeBatch.SetContext(&flowFuncContext);
    EXPECT_EQ(timeBatch.Init(), FLOW_FUNC_SUCCESS);
    std::vector<std::shared_ptr<FlowMsg>> inputMsgs;
    std::vector<int64_t> shape = {1, 2, 3};
    TensorDataType dataType = TensorDataType::DT_INT32;
    MbufHead mbufHead;
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, mbufHead);
    inputMsgs.emplace_back(mbufFlowMsg);
    inputMsgs.emplace_back(mbufFlowMsg);
    EXPECT_EQ(timeBatch.Proc(inputMsgs), FLOW_FUNC_SUCCESS);
    EXPECT_EQ(timeBatch.input_cache_.size(), 2);
    std::vector<std::shared_ptr<FlowMsg>> inputMsgs2;
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg2 = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, mbufHead);
    mbufFlowMsg2->SetFlowFlags(1);
    inputMsgs2.emplace_back(mbufFlowMsg2);
    inputMsgs2.emplace_back(mbufFlowMsg2);
    MOCKER_CPP_VIRTUAL(flowFuncContext, &FlowFuncContext::SetOutput,
        int32_t(FlowFuncContext::*)(uint32_t, std::shared_ptr<FlowMsg>)).stubs().will(returnValue(FLOW_FUNC_SUCCESS));
    EXPECT_EQ(timeBatch.Proc(inputMsgs2), FLOW_FUNC_SUCCESS);
    EXPECT_EQ(timeBatch.input_cache_.size(), 0);
}

TEST_F(TimeBatchFlowFuncUTest, proc_success_output_drop)
{
    TimeBatchFlowFunc timeBatch;
    std::map<std::string, std::shared_ptr<const AttrValue>> attrs = CreateAttrs(1, -1, true);
    FlowFuncContext flowFuncContext = CreateTimeBatchFlowFuncContext(attrs);
    timeBatch.SetContext(&flowFuncContext);
    EXPECT_EQ(timeBatch.Init(), FLOW_FUNC_SUCCESS);
    std::vector<std::shared_ptr<FlowMsg>> inputMsgs;
    std::vector<int64_t> shape = {1, 2, 3};
    TensorDataType dataType = TensorDataType::DT_INT32;
    MbufHead mbufHead;
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, mbufHead);
    inputMsgs.emplace_back(mbufFlowMsg);
    inputMsgs.emplace_back(mbufFlowMsg);
    EXPECT_EQ(timeBatch.Proc(inputMsgs), FLOW_FUNC_SUCCESS);
    EXPECT_EQ(timeBatch.input_cache_.size(), 2);
    std::vector<std::shared_ptr<FlowMsg>> inputMsgs2;
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg2 = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, mbufHead);
    mbufFlowMsg2->SetFlowFlags(1);
    inputMsgs2.emplace_back(mbufFlowMsg2);
    inputMsgs2.emplace_back(mbufFlowMsg2);
    MOCKER_CPP_VIRTUAL(flowFuncContext, &FlowFuncContext::SetOutput,
        int32_t(FlowFuncContext::*)(uint32_t, std::shared_ptr<FlowMsg>)).stubs().will(returnValue(FLOW_FUNC_SUCCESS));
    EXPECT_EQ(timeBatch.Proc(inputMsgs2), FLOW_FUNC_SUCCESS);
    EXPECT_EQ(timeBatch.input_cache_.size(), 0);
}
}