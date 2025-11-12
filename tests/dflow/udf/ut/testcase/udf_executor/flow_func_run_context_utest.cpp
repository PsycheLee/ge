/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.
 * Description:
 */

#include "gtest/gtest.h"
#define private public

#include "flow_func/flow_func_run_context.h"

#undef private
#include "mockcpp/mockcpp.hpp"
#include "securec.h"
#include "model/attr_value_impl.h"
#include "dlog_pub.h"

namespace FlowFunc {
namespace {
struct MbufImpl {
    uint32_t mbufSize;
    uint8_t reserveHead[256];
    RuntimeTensorDesc tensorDesc;
    uint8_t data[3072];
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
}
class FlowFuncRunContextUTest : public testing::Test {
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
        MOCKER(halMbufCopyRef).defaults().will(invoke(halMbufCopyRefStub));
    }

    virtual void TearDown()
    {
        GlobalMockObject::verify();
    }
};

TEST_F(FlowFuncRunContextUTest, SetInputMbufHead_failed)
{
    std::shared_ptr<FlowFuncParams> flowFuncParam(new (std::nothrow) FlowFuncParams("pp1", 1, 1, 0, 0));
    ASSERT_NE(flowFuncParam, nullptr);
    FlowFuncRunContext flowFuncRunContext{0, flowFuncParam, nullptr};
    MbufInfo mbufInfo;
    EXPECT_EQ(flowFuncRunContext.SetInputMbufHead(mbufInfo), FLOW_FUNC_ERR_PARAM_INVALID);
    uint8_t head[257];
    mbufInfo.head_buf = head;
    mbufInfo.head_buf_len = 257;
    EXPECT_EQ(flowFuncRunContext.SetInputMbufHead(mbufInfo), FLOW_FUNC_ERR_PARAM_INVALID);
    mbufInfo.head_buf_len = 256;
    MOCKER(memcpy_s).stubs().will(returnValue(-1));
    EXPECT_EQ(flowFuncRunContext.SetInputMbufHead(mbufInfo), FLOW_FUNC_FAILED);
}

TEST_F(FlowFuncRunContextUTest, GetUserData_success)
{
    std::shared_ptr<FlowFuncParams> flowFuncParam(new (std::nothrow) FlowFuncParams("pp", 1, 1, 0, 0));
    ASSERT_NE(flowFuncParam, nullptr);
    FlowFuncRunContext flowFuncRunContext{0, flowFuncParam, nullptr};
    MbufInfo mbufInfo;
    int64_t head[32] = {};
    int64_t user_data = 8;
    head[0] = user_data;
    head[1] = user_data;
    mbufInfo.head_buf = head;
    mbufInfo.head_buf_len = 256;
    EXPECT_EQ(flowFuncRunContext.SetInputMbufHead(mbufInfo), FLOW_FUNC_SUCCESS);
    int64_t b = 0;
    EXPECT_EQ(flowFuncRunContext.GetUserData(&b, sizeof(int64_t)), FLOW_FUNC_SUCCESS);
    EXPECT_EQ(b, user_data);
    b = 0;
    EXPECT_EQ(flowFuncRunContext.GetUserData(&b, sizeof(int64_t), sizeof(int64_t)), FLOW_FUNC_SUCCESS);
    EXPECT_EQ(b, user_data);
}

TEST_F(FlowFuncRunContextUTest, GetUserData_failed)
{
    std::shared_ptr<FlowFuncParams> flowFuncParam(new (std::nothrow) FlowFuncParams("pp", 1, 1, 0, 0));
    ASSERT_NE(flowFuncParam, nullptr);
    FlowFuncRunContext flowFuncRunContext{0, flowFuncParam, nullptr};
    int32_t b = 0;
    EXPECT_EQ(flowFuncRunContext.GetUserData(&b, sizeof(int32_t)), FLOW_FUNC_FAILED);
    MbufInfo mbufInfo;
    uint8_t head[256] = {};
    mbufInfo.head_buf = head;
    mbufInfo.head_buf_len = 1;
    EXPECT_EQ(flowFuncRunContext.SetInputMbufHead(mbufInfo), FLOW_FUNC_ERR_PARAM_INVALID);

    mbufInfo.head_buf_len = 256;
    EXPECT_EQ(flowFuncRunContext.SetInputMbufHead(mbufInfo), FLOW_FUNC_SUCCESS);
    EXPECT_EQ(flowFuncRunContext.GetUserData(nullptr, 0), FLOW_FUNC_ERR_PARAM_INVALID);
    EXPECT_EQ(flowFuncRunContext.GetUserData(&b, 0), FLOW_FUNC_ERR_PARAM_INVALID);
    EXPECT_EQ(flowFuncRunContext.GetUserData(&b, sizeof(int32_t), 64), FLOW_FUNC_ERR_PARAM_INVALID);

    MOCKER(memcpy_s).stubs().will(returnValue(-1));
    EXPECT_EQ(flowFuncRunContext.GetUserData(&b, sizeof(int32_t)), FLOW_FUNC_FAILED);
}

TEST_F(FlowFuncRunContextUTest, SetOutPutWithBalanceOptionsScatter)
{
    std::shared_ptr<FlowFuncParams> flowFuncParam(new(std::nothrow) FlowFuncParams("pp", 1, 1, 0, 0));
    ASSERT_NE(flowFuncParam, nullptr);
    ff::udf::AttrValue balanceAttr;
    balanceAttr.set_b(true);
    auto attrImpl = std::make_shared<AttrValueImpl>(balanceAttr);
    std::map<std::string, std::shared_ptr<const AttrValue>> attrMap;
    attrMap.emplace("_balance_scatter", attrImpl);
    flowFuncParam->SetAttrMap(attrMap);
    flowFuncParam->Init();
    std::shared_ptr<FlowMsg> outMsg;
    auto callbackFunc = [&outMsg](uint32_t outIdx, const std::shared_ptr<FlowMsg> &flowMsg) {
        outMsg = flowMsg;
        return FLOW_FUNC_SUCCESS;
    };
    FlowFuncRunContext flowFuncRunContext(0, flowFuncParam, callbackFunc);
    auto msg = flowFuncRunContext.AllocTensorMsg({2, 2}, TensorDataType::DT_INT32);

    OutOptions options;
    auto balanceConfig = options.MutableBalanceConfig();
    balanceConfig->SetAffinityPolicy(AffinityPolicy::NO_AFFINITY);
    int32_t posRow = 1;
    int32_t posCol = 2;
    balanceConfig->SetDataPos({{posRow, posCol}});
    BalanceWeight weight;
    weight.rowNum = 3;
    weight.colNum = 4;
    balanceConfig->SetBalanceWeight(weight);

    int32_t ret = flowFuncRunContext.SetOutput(0, msg, options);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    auto mbufMsg = std::dynamic_pointer_cast<MbufFlowMsg>(outMsg);
    const auto &mbugInfo = mbufMsg->GetMbufInfo();
    auto head_buf = static_cast<const char *>(mbugInfo.head_buf) + mbugInfo.head_buf_len - sizeof(MbufHeadMsg);
    const auto *headMsg = reinterpret_cast<const MbufHeadMsg *>(head_buf);
    EXPECT_EQ(headMsg->data_label, posRow * weight.colNum + posCol + 1);
    EXPECT_EQ(headMsg->route_label, posRow * weight.colNum + posCol + 1);
}

TEST_F(FlowFuncRunContextUTest, SetOutPutWithBalanceOptionsGatherRowAffinity)
{
    std::shared_ptr<FlowFuncParams> flowFuncParam(new(std::nothrow) FlowFuncParams("pp", 1, 1, 0, 0));
    ASSERT_NE(flowFuncParam, nullptr);
    ff::udf::AttrValue balanceAttr;
    balanceAttr.set_b(true);
    auto attrImpl = std::make_shared<AttrValueImpl>(balanceAttr);
    std::map<std::string, std::shared_ptr<const AttrValue>> attrMap;
    attrMap.emplace("_balance_gather", attrImpl);
    flowFuncParam->SetAttrMap(attrMap);
    flowFuncParam->Init();
    std::shared_ptr<FlowMsg> outMsg;
    auto callbackFunc = [&outMsg](uint32_t outIdx, const std::shared_ptr<FlowMsg> &flowMsg) {
        outMsg = flowMsg;
        return FLOW_FUNC_SUCCESS;
    };
    FlowFuncRunContext flowFuncRunContext(0, flowFuncParam, callbackFunc);
    auto msg = flowFuncRunContext.AllocTensorMsg({2, 2}, TensorDataType::DT_INT32);

    OutOptions options;
    auto balanceConfig = options.MutableBalanceConfig();
    balanceConfig->SetAffinityPolicy(AffinityPolicy::ROW_AFFINITY);
    int32_t posRow = 1;
    int32_t posCol = 2;
    balanceConfig->SetDataPos({{posRow, posCol}});
    BalanceWeight weight;
    weight.rowNum = 3;
    weight.colNum = 4;
    balanceConfig->SetBalanceWeight(weight);

    int32_t ret = flowFuncRunContext.SetOutput(0, msg, options);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    auto mbufMsg = std::dynamic_pointer_cast<MbufFlowMsg>(outMsg);
    const auto &mbugInfo = mbufMsg->GetMbufInfo();
    auto head_buf = static_cast<const char *>(mbugInfo.head_buf) + mbugInfo.head_buf_len - sizeof(MbufHeadMsg);
    const auto *headMsg = reinterpret_cast<const MbufHeadMsg *>(head_buf);
    EXPECT_EQ(headMsg->data_label, posRow * weight.colNum + posCol + 1);
    EXPECT_EQ(headMsg->route_label, posRow + 1);
}

TEST_F(FlowFuncRunContextUTest, SetOutPutWithBalanceOptionsGatherColAffinity)
{
    std::shared_ptr<FlowFuncParams> flowFuncParam(new(std::nothrow) FlowFuncParams("pp", 1, 1, 0, 0));
    ASSERT_NE(flowFuncParam, nullptr);
    ff::udf::AttrValue balanceAttr;
    balanceAttr.set_b(true);
    auto attrImpl = std::make_shared<AttrValueImpl>(balanceAttr);
    std::map<std::string, std::shared_ptr<const AttrValue>> attrMap;
    attrMap.emplace("_balance_gather", attrImpl);
    flowFuncParam->SetAttrMap(attrMap);
    flowFuncParam->Init();
    std::shared_ptr<FlowMsg> outMsg;
    auto callbackFunc = [&outMsg](uint32_t outIdx, const std::shared_ptr<FlowMsg> &flowMsg) {
        outMsg = flowMsg;
        return FLOW_FUNC_SUCCESS;
    };
    FlowFuncRunContext flowFuncRunContext(0, flowFuncParam, callbackFunc);
    auto msg = flowFuncRunContext.AllocTensorMsg({2, 2}, TensorDataType::DT_INT32);

    OutOptions options;
    auto balanceConfig = options.MutableBalanceConfig();
    balanceConfig->SetAffinityPolicy(AffinityPolicy::COL_AFFINITY);
    int32_t posRow = 1;
    int32_t posCol = 2;
    balanceConfig->SetDataPos({{posRow, posCol}});
    BalanceWeight weight;
    weight.rowNum = 3;
    weight.colNum = 4;
    balanceConfig->SetBalanceWeight(weight);

    int32_t ret = flowFuncRunContext.SetOutput(0, msg, options);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    auto mbufMsg = std::dynamic_pointer_cast<MbufFlowMsg>(outMsg);
    const auto &mbugInfo = mbufMsg->GetMbufInfo();
    auto head_buf = static_cast<const char *>(mbugInfo.head_buf) + mbugInfo.head_buf_len - sizeof(MbufHeadMsg);
    const auto *headMsg = reinterpret_cast<const MbufHeadMsg *>(head_buf);
    EXPECT_EQ(headMsg->data_label, posRow * weight.colNum + posCol + 1);
    EXPECT_EQ(headMsg->route_label, posCol + 1);
}

TEST_F(FlowFuncRunContextUTest, SetOutPutWithBalanceOptionsMisMatch)
{
    std::shared_ptr<FlowFuncParams> flowFuncParam(new(std::nothrow) FlowFuncParams("pp", 1, 1, 0, 0));
    ASSERT_NE(flowFuncParam, nullptr);
    ff::udf::AttrValue balanceAttr;
    balanceAttr.set_b(true);
    auto attrImpl = std::make_shared<AttrValueImpl>(balanceAttr);
    std::map<std::string, std::shared_ptr<const AttrValue>> attrMap;
    attrMap.emplace("_balance_gather", attrImpl);
    flowFuncParam->SetAttrMap(attrMap);
    flowFuncParam->Init();
    auto callbackFunc = [](uint32_t outIdx, const std::shared_ptr<FlowMsg> &flowMsg) {
        return FLOW_FUNC_SUCCESS;
    };
    FlowFuncRunContext flowFuncRunContext(0, flowFuncParam, callbackFunc);
    auto msg = flowFuncRunContext.AllocTensorMsg({2, 2}, TensorDataType::DT_INT32);

    OutOptions options;
    auto balanceConfig = options.MutableBalanceConfig();
    // gather not support NO_AFFINITY
    balanceConfig->SetAffinityPolicy(AffinityPolicy::NO_AFFINITY);
    int32_t posRow = 1;
    int32_t posCol = 2;
    balanceConfig->SetDataPos({{posRow, posCol}});
    BalanceWeight weight;
    weight.rowNum = 3;
    weight.colNum = 4;
    balanceConfig->SetBalanceWeight(weight);

    int32_t ret = flowFuncRunContext.SetOutput(0, msg, options);
    EXPECT_NE(ret, FLOW_FUNC_SUCCESS);
}

TEST_F(FlowFuncRunContextUTest, AllocTensorListMsgSucc)
{
    std::shared_ptr<FlowFuncParams> flowFuncParam(new(std::nothrow) FlowFuncParams("pp", 1, 1, 0, 0));
    ASSERT_NE(flowFuncParam, nullptr);
    ff::udf::AttrValue balanceAttr;
    std::map<std::string, std::shared_ptr<const AttrValue>> attrMap;
    flowFuncParam->SetAttrMap(attrMap);
    flowFuncParam->Init();
    auto callbackFunc = [](uint32_t outIdx, const std::shared_ptr<FlowMsg> &flowMsg) {
        return FLOW_FUNC_SUCCESS;
    };
    FlowFuncRunContext flowFuncRunContext(0, flowFuncParam, callbackFunc);
    auto msg = flowFuncRunContext.AllocTensorListMsg({{2, 2}, {4, 4}},
        {TensorDataType::DT_INT32, TensorDataType::DT_INT32});
    auto list = msg->GetTensorList();
    EXPECT_EQ(list.size(), 2);
    EXPECT_EQ(list[0]->GetDataBufferSize(), 512);
    EXPECT_EQ(list[1]->GetDataBufferSize(), 512);
    auto *ptr1 = static_cast<uint8_t *>(list[0]->GetData());
    auto *ptr2 = static_cast<uint8_t *>(list[1]->GetData());
    EXPECT_EQ(ptr2 - ptr1, sizeof(RuntimeTensorDesc) + 512);
}

TEST_F(FlowFuncRunContextUTest, AllocTensorListMsgAlignInvalid)
{
    std::shared_ptr<FlowFuncParams> flowFuncParam(new(std::nothrow) FlowFuncParams("pp", 1, 1, 0, 0));
    ASSERT_NE(flowFuncParam, nullptr);
    ff::udf::AttrValue balanceAttr;
    std::map<std::string, std::shared_ptr<const AttrValue>> attrMap;
    flowFuncParam->SetAttrMap(attrMap);
    flowFuncParam->Init();
    auto callbackFunc = [](uint32_t outIdx, const std::shared_ptr<FlowMsg> &flowMsg) {
        return FLOW_FUNC_SUCCESS;
    };
    FlowFuncRunContext flowFuncRunContext(0, flowFuncParam, callbackFunc);
    auto msg = flowFuncRunContext.AllocTensorListMsg({{2, 2}, {4, 4}},
        {TensorDataType::DT_INT32, TensorDataType::DT_INT32}, 16);
    EXPECT_EQ(msg, nullptr);
    msg = flowFuncRunContext.AllocTensorListMsg({{2, 2}, {4, 4}},
        {TensorDataType::DT_INT32, TensorDataType::DT_INT32}, 65);
    EXPECT_EQ(msg, nullptr);
}

TEST_F(FlowFuncRunContextUTest, SetMultiOutput)
{
    std::shared_ptr<FlowFuncParams> flowFuncParam(new(std::nothrow) FlowFuncParams("pp", 1, 1, 0, 0));
    ASSERT_NE(flowFuncParam, nullptr);
    ff::udf::AttrValue balanceAttr;
    balanceAttr.set_b(true);
    auto attrImpl = std::make_shared<AttrValueImpl>(balanceAttr);
    std::map<std::string, std::shared_ptr<const AttrValue>> attrMap;
    attrMap.emplace("_balance_gather", attrImpl);
    flowFuncParam->SetAttrMap(attrMap);
    flowFuncParam->Init();
    std::vector<std::shared_ptr<FlowMsg>> outMsgs;
    auto callbackFunc = [&outMsgs](uint32_t outIdx, const std::shared_ptr<FlowMsg> &flowMsg) {
        outMsgs.emplace_back(flowMsg);
        return FLOW_FUNC_SUCCESS;
    };
    FlowFuncRunContext flowFuncRunContext(0, flowFuncParam, callbackFunc);
    auto msg1 = flowFuncRunContext.AllocTensorMsg({2, 2}, TensorDataType::DT_INT32);
    auto msg2 = flowFuncRunContext.AllocTensorMsg({2, 2}, TensorDataType::DT_INT32);

    OutOptions options;
    auto balanceConfig = options.MutableBalanceConfig();
    balanceConfig->SetAffinityPolicy(AffinityPolicy::ROW_AFFINITY);
    int32_t posRow1 = 1;
    int32_t posCol1 = 2;
    int32_t posRow2 = 3;
    int32_t posCol2 = 4;
    balanceConfig->SetDataPos({{posRow1, posCol1}, {posRow2, posCol2}});
    BalanceWeight weight;
    weight.rowNum = 5;
    weight.colNum = 6;
    balanceConfig->SetBalanceWeight(weight);

    int32_t ret = flowFuncRunContext.SetMultiOutputs(0, {msg1, msg2}, options);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ASSERT_EQ(outMsgs.size(), 2);
    auto mbufMsg1 = std::dynamic_pointer_cast<MbufFlowMsg>(outMsgs[0]);
    auto mbufMsg2 = std::dynamic_pointer_cast<MbufFlowMsg>(outMsgs[1]);
    const auto &mbugInfo1 = mbufMsg1->GetMbufInfo();
    const auto &mbugInfo2 = mbufMsg2->GetMbufInfo();
    auto headBuf1 = static_cast<const char *>(mbugInfo1.head_buf) + mbugInfo1.head_buf_len - sizeof(MbufHeadMsg);
    auto headBuf2 = static_cast<const char *>(mbugInfo2.head_buf) + mbugInfo2.head_buf_len - sizeof(MbufHeadMsg);
    const auto *headMsg1 = reinterpret_cast<const MbufHeadMsg *>(headBuf1);
    const auto *headMsg2 = reinterpret_cast<const MbufHeadMsg *>(headBuf2);
    EXPECT_EQ(headMsg1->data_label, posRow1 * weight.colNum + posCol1 + 1);
    EXPECT_EQ(headMsg1->route_label, posRow1 + 1);

    EXPECT_EQ(headMsg2->data_label, posRow2 * weight.colNum + posCol2 + 1);
    EXPECT_EQ(headMsg2->route_label, posRow2 + 1);
}

TEST_F(FlowFuncRunContextUTest, RaiseExceptionSucc)
{
    const uint32_t privSize = 256;
    uint8_t privInfo[privSize];
    MbufHeadMsg *headMsg = reinterpret_cast<MbufHeadMsg *>(privInfo + privSize - sizeof(MbufHeadMsg));
    headMsg->trans_id = 100;
    MbufInfo info;
    info.head_buf = reinterpret_cast<void *>(privInfo);
    info.head_buf_len = privSize;
    std::vector<uint32_t> inputQueueIds = {1, 2};
    std::vector<uint32_t> outputQueueIds = {3, 4};
    std::shared_ptr<FlowFuncParams> flowFuncParam(
        new(std::nothrow) FlowFuncParams("pp1", inputQueueIds.size(), outputQueueIds.size(), 0, 0));
    FlowFuncRunContext flowFuncRunContext(0, flowFuncParam, nullptr, 0);
    flowFuncRunContext.SetInputMbufHead(info);
    MOCKER(halEschedSubmitEvent).stubs().will(returnValue(DRV_ERROR_NONE));
    flowFuncRunContext.RaiseException(1000, 2);
    EXPECT_EQ(flowFuncRunContext.trans_id_to_exception_raised_.size(), 1);
    EXPECT_EQ(flowFuncRunContext.trans_id_to_exception_raised_.cbegin()->first, 100);
    EXPECT_EQ(flowFuncRunContext.trans_id_to_exception_raised_.cbegin()->second.trans_id, 100);
    EXPECT_EQ(flowFuncRunContext.trans_id_to_exception_raised_.cbegin()->second.user_context_id, 2);
    EXPECT_EQ(flowFuncRunContext.trans_id_to_exception_raised_.cbegin()->second.exp_code, 1000);
    // 同一个transid第二次抛出异常不会生效
    flowFuncRunContext.RaiseException(1001, 3);
    EXPECT_EQ(flowFuncRunContext.trans_id_to_exception_raised_.size(), 1);
    EXPECT_EQ(flowFuncRunContext.trans_id_to_exception_raised_.cbegin()->first, 100);
    EXPECT_EQ(flowFuncRunContext.trans_id_to_exception_raised_.cbegin()->second.trans_id, 100);
    EXPECT_EQ(flowFuncRunContext.trans_id_to_exception_raised_.cbegin()->second.user_context_id, 2);
    EXPECT_EQ(flowFuncRunContext.trans_id_to_exception_raised_.cbegin()->second.exp_code, 1000);

    // transid不同可以继续抛异常
    headMsg->trans_id = 101;
    flowFuncRunContext.SetInputMbufHead(info);
    flowFuncRunContext.RaiseException(1001, 3);
    EXPECT_EQ(flowFuncRunContext.trans_id_to_exception_raised_.size(), 2);
    EXPECT_EQ(flowFuncRunContext.trans_id_to_exception_raised_.cbegin()->first, 100);
    EXPECT_EQ(flowFuncRunContext.trans_id_to_exception_raised_.cbegin()->second.trans_id, 100);
    EXPECT_EQ(flowFuncRunContext.trans_id_to_exception_raised_.cbegin()->second.user_context_id, 2);
    EXPECT_EQ(flowFuncRunContext.trans_id_to_exception_raised_.cbegin()->second.exp_code, 1000);
    EXPECT_EQ(flowFuncRunContext.trans_id_to_exception_raised_.rbegin()->first, 101);
    EXPECT_EQ(flowFuncRunContext.trans_id_to_exception_raised_.rbegin()->second.trans_id, 101);
    EXPECT_EQ(flowFuncRunContext.trans_id_to_exception_raised_.rbegin()->second.user_context_id, 3);
    EXPECT_EQ(flowFuncRunContext.trans_id_to_exception_raised_.rbegin()->second.exp_code, 1001);
}

TEST_F(FlowFuncRunContextUTest, RaiseExceptionFailed)
{
    const uint32_t privSize = 256;
    uint8_t privInfo[privSize];
    MbufHeadMsg *headMsg = reinterpret_cast<MbufHeadMsg *>(privInfo + privSize - sizeof(MbufHeadMsg));
    headMsg->trans_id = 100;
    MbufInfo info;
    info.head_buf = reinterpret_cast<void *>(privInfo);
    info.head_buf_len = privSize;
    std::vector<uint32_t> inputQueueIds = {1, 2};
    std::vector<uint32_t> outputQueueIds = {3, 4};
    std::shared_ptr<FlowFuncParams> flowFuncParam(
        new(std::nothrow) FlowFuncParams("pp1", inputQueueIds.size(), outputQueueIds.size(), 0, 0));
    FlowFuncRunContext flowFuncRunContext(0, flowFuncParam, nullptr, 0);
    flowFuncRunContext.SetInputMbufHead(info);
    MOCKER(halEschedSubmitEvent).stubs().will(returnValue(100));
    flowFuncRunContext.RaiseException(1000, 2);
    EXPECT_EQ(flowFuncRunContext.trans_id_to_exception_raised_.size(), 1);
}

TEST_F(FlowFuncRunContextUTest, GetExceptionByTransIdFailed)
{
    std::vector<uint32_t> inputQueueIds = {1, 2};
    std::vector<uint32_t> outputQueueIds = {3, 4};
    std::shared_ptr<FlowFuncParams> flowFuncParam(
        new(std::nothrow) FlowFuncParams("pp1", inputQueueIds.size(), outputQueueIds.size(), 0, 0));
    FlowFuncRunContext flowFuncRunContext(0, flowFuncParam, nullptr, 0);
    UdfExceptionInfo info{};
    EXPECT_EQ(flowFuncRunContext.GetExceptionByTransId(0, info), FLOW_FUNC_FAILED);
}

TEST_F(FlowFuncRunContextUTest, GetExceptionSucc)
{
    const uint32_t privSize = 256;
    uint8_t privInfo[privSize];
    MbufHeadMsg *headMsg = reinterpret_cast<MbufHeadMsg *>(privInfo + privSize - sizeof(MbufHeadMsg));
    headMsg->trans_id = 100;
    MbufInfo info;
    info.head_buf = reinterpret_cast<void *>(privInfo);
    info.head_buf_len = privSize;
    std::vector<uint32_t> inputQueueIds = {1, 2};
    std::vector<uint32_t> outputQueueIds = {3, 4};
    std::shared_ptr<FlowFuncParams> flowFuncParam(
        new(std::nothrow) FlowFuncParams("pp1", inputQueueIds.size(), outputQueueIds.size(), 0, 0));
    FlowFuncRunContext flowFuncRunContext(0, flowFuncParam, nullptr, 0);
    UdfExceptionInfo expInfo{};
    expInfo.exp_code = -1;
    expInfo.trans_id = 1000;
    expInfo.user_context_id = 1001;
    flowFuncRunContext.RecordException(expInfo);
    int32_t exp_code = 0;
    uint64_t user_context_id = 1;
    EXPECT_EQ(flowFuncRunContext.GetException(exp_code, user_context_id), true);
    EXPECT_EQ(exp_code, expInfo.exp_code);
    EXPECT_EQ(user_context_id, expInfo.user_context_id);
}

TEST_F(FlowFuncRunContextUTest, SetMultiOutputParamCheck_num_mismatch)
{
    std::shared_ptr<FlowFuncParams> flowFuncParam(new(std::nothrow) FlowFuncParams("pp", 1, 1, 0, 0));
    ASSERT_NE(flowFuncParam, nullptr);
    ff::udf::AttrValue balanceAttr;
    balanceAttr.set_b(true);
    auto attrImpl = std::make_shared<AttrValueImpl>(balanceAttr);
    std::map<std::string, std::shared_ptr<const AttrValue>> attrMap;
    attrMap.emplace("_balance_gather", attrImpl);
    flowFuncParam->SetAttrMap(attrMap);
    flowFuncParam->Init();
    auto callbackFunc = [](uint32_t outIdx, const std::shared_ptr<FlowMsg> &flowMsg) {
        return FLOW_FUNC_SUCCESS;
    };
    FlowFuncRunContext flowFuncRunContext(0, flowFuncParam, callbackFunc);
    auto msg1 = flowFuncRunContext.AllocTensorMsg({2, 2}, TensorDataType::DT_INT32);
    auto msg2 = flowFuncRunContext.AllocTensorMsg({2, 2}, TensorDataType::DT_INT32);

    OutOptions options;
    auto balanceConfig = options.MutableBalanceConfig();
    balanceConfig->SetAffinityPolicy(AffinityPolicy::ROW_AFFINITY);
    int32_t posRow1 = 1;
    int32_t posCol1 = 2;
    int32_t posRow2 = 3;
    int32_t posCol2 = 4;
    balanceConfig->SetDataPos({{posRow1, posCol1}, {posRow2, posCol2}});
    BalanceWeight weight;
    weight.rowNum = 5;
    weight.colNum = 6;
    balanceConfig->SetBalanceWeight(weight);

    int32_t ret = flowFuncRunContext.SetMultiOutputs(0, {msg1}, options);
    EXPECT_NE(ret, FLOW_FUNC_SUCCESS);
}

TEST_F(FlowFuncRunContextUTest, SetMultiOutputNoBalanceOptions)
{
    std::shared_ptr<FlowFuncParams> flowFuncParam(new(std::nothrow) FlowFuncParams("pp", 1, 1, 0, 0));
    ASSERT_NE(flowFuncParam, nullptr);
    flowFuncParam->Init();
    std::vector<std::shared_ptr<FlowMsg>> outMsgs;
    auto callbackFunc = [&outMsgs](uint32_t outIdx, const std::shared_ptr<FlowMsg> &flowMsg) {
        outMsgs.emplace_back(flowMsg);
        return FLOW_FUNC_SUCCESS;
    };
    FlowFuncRunContext flowFuncRunContext(0, flowFuncParam, callbackFunc);
    auto msg1 = flowFuncRunContext.AllocTensorMsg({2, 2}, TensorDataType::DT_INT32);
    auto msg2 = flowFuncRunContext.AllocTensorMsg({2, 2}, TensorDataType::DT_INT32);

    OutOptions options;
    int32_t ret = flowFuncRunContext.SetMultiOutputs(0, {msg1, msg2}, options);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ASSERT_EQ(outMsgs.size(), 2);
    auto mbufMsg1 = std::dynamic_pointer_cast<MbufFlowMsg>(outMsgs[0]);
    auto mbufMsg2 = std::dynamic_pointer_cast<MbufFlowMsg>(outMsgs[1]);
    const auto &mbugInfo1 = mbufMsg1->GetMbufInfo();
    const auto &mbugInfo2 = mbufMsg2->GetMbufInfo();
    auto headBuf1 = static_cast<const char *>(mbugInfo1.head_buf) + mbugInfo1.head_buf_len - sizeof(MbufHeadMsg);
    auto headBuf2 = static_cast<const char *>(mbugInfo2.head_buf) + mbugInfo2.head_buf_len - sizeof(MbufHeadMsg);
    const auto *headMsg1 = reinterpret_cast<const MbufHeadMsg *>(headBuf1);
    const auto *headMsg2 = reinterpret_cast<const MbufHeadMsg *>(headBuf2);
    EXPECT_EQ(headMsg1->data_label, 0);
    EXPECT_EQ(headMsg1->route_label, 0);
    EXPECT_EQ(headMsg2->data_label,0);
    EXPECT_EQ(headMsg2->route_label, 0);
}

TEST_F(FlowFuncRunContextUTest, SetMultiOutputBalanceParamCheck)
{
    std::shared_ptr<FlowFuncParams> flowFuncParam(new(std::nothrow) FlowFuncParams("pp", 1, 1, 0, 0));
    ASSERT_NE(flowFuncParam, nullptr);
    ff::udf::AttrValue balanceAttr;
    balanceAttr.set_b(true);
    auto attrImpl = std::make_shared<AttrValueImpl>(balanceAttr);
    std::map<std::string, std::shared_ptr<const AttrValue>> attrMap;
    attrMap.emplace("_balance_scatter", attrImpl);
    flowFuncParam->SetAttrMap(attrMap);
    flowFuncParam->Init();
    auto callbackFunc = [](uint32_t outIdx, const std::shared_ptr<FlowMsg> &flowMsg) {
        return FLOW_FUNC_SUCCESS;
    };
    FlowFuncRunContext flowFuncRunContext(0, flowFuncParam, callbackFunc);
    auto msg1 = flowFuncRunContext.AllocTensorMsg({2, 2}, TensorDataType::DT_INT32);
    auto msg2 = flowFuncRunContext.AllocTensorMsg({2, 2}, TensorDataType::DT_INT32);

    OutOptions options;
    auto balanceConfig = options.MutableBalanceConfig();
    // scatter not support row affinity
    balanceConfig->SetAffinityPolicy(AffinityPolicy::ROW_AFFINITY);
    balanceConfig->SetDataPos({{1, 2}, {3, 4}});
    BalanceWeight weight;
    weight.rowNum = 5;
    weight.colNum = 5;
    balanceConfig->SetBalanceWeight(weight);
    int32_t ret = flowFuncRunContext.SetMultiOutputs(0, {msg1, msg2}, options);
    EXPECT_NE(ret, FLOW_FUNC_SUCCESS);

    balanceConfig->SetAffinityPolicy(AffinityPolicy::NO_AFFINITY);
    balanceConfig->SetDataPos({{1, 2}, {3, 4}});
    weight.rowNum = 4;
    weight.colNum = 4; // little than max pos
    balanceConfig->SetBalanceWeight(weight);
    ret = flowFuncRunContext.SetMultiOutputs(0, {msg1, msg2}, options);
    EXPECT_NE(ret, FLOW_FUNC_SUCCESS);

    balanceConfig->SetDataPos({{-1, 0}, {1, 2}});
    ret = flowFuncRunContext.SetMultiOutputs(0, {msg1, msg2}, options);
    EXPECT_NE(ret, FLOW_FUNC_SUCCESS);
    balanceConfig->SetDataPos({{1, 2}, {3, 4}});
    weight.rowNum = 10000;
    weight.colNum = 10000; // too large
    balanceConfig->SetBalanceWeight(weight);
    ret = flowFuncRunContext.SetMultiOutputs(0, {msg1, msg2}, options);
    EXPECT_NE(ret, FLOW_FUNC_SUCCESS);
    weight.rowNum = -1;  // too small
    weight.colNum = 1024;
    balanceConfig->SetBalanceWeight(weight);
    ret = flowFuncRunContext.SetMultiOutputs(0, {msg1, msg2}, options);
    EXPECT_NE(ret, FLOW_FUNC_SUCCESS);
}

TEST_F(FlowFuncRunContextUTest, AllocTensorMsgWithAlign_RANGE_CHECK)
{
    std::vector<uint32_t> inputQueueIds = {1, 2};
    std::vector<uint32_t> outputQueueIds = {3, 4};
    std::shared_ptr<FlowFuncParams> flowFuncParam(
        new(std::nothrow) FlowFuncParams("pp1", inputQueueIds.size(), outputQueueIds.size(), 0, 0));
    std::shared_ptr<FlowFuncRunContext> flowFuncRunContext(
        new(std::nothrow) FlowFuncRunContext(0, flowFuncParam, nullptr));
    EXPECT_EQ(flowFuncRunContext->AllocTensorMsgWithAlign({1, 2, 3}, TensorDataType::DT_FLOAT, 0), nullptr);
    EXPECT_EQ(flowFuncRunContext->AllocTensorMsgWithAlign({1, 2, 3}, TensorDataType::DT_FLOAT, 1), nullptr);
    EXPECT_EQ(flowFuncRunContext->AllocTensorMsgWithAlign({1, 2, 3}, TensorDataType::DT_FLOAT, 16), nullptr);
    EXPECT_NE(flowFuncRunContext->AllocTensorMsgWithAlign({1, 2, 3}, TensorDataType::DT_FLOAT, 32), nullptr);
    // can not be divide by 1024
    EXPECT_EQ(flowFuncRunContext->AllocTensorMsgWithAlign({1, 2, 3}, TensorDataType::DT_FLOAT, 48), nullptr);
    EXPECT_NE(flowFuncRunContext->AllocTensorMsgWithAlign({1, 2, 3}, TensorDataType::DT_FLOAT, 64), nullptr);
    EXPECT_NE(flowFuncRunContext->AllocTensorMsgWithAlign({1, 2, 3}, TensorDataType::DT_FLOAT, 128), nullptr);
    EXPECT_NE(flowFuncRunContext->AllocTensorMsgWithAlign({1, 2, 3}, TensorDataType::DT_FLOAT, 256), nullptr);
    EXPECT_NE(flowFuncRunContext->AllocTensorMsgWithAlign({1, 2, 3}, TensorDataType::DT_FLOAT, 512), nullptr);
    EXPECT_NE(flowFuncRunContext->AllocTensorMsgWithAlign({1, 2, 3}, TensorDataType::DT_FLOAT, 1024), nullptr);
    EXPECT_EQ(flowFuncRunContext->AllocTensorMsgWithAlign({1, 2, 3}, TensorDataType::DT_FLOAT, 2048), nullptr);
}

TEST_F(FlowFuncRunContextUTest, AllocRawDataMsg)
{
    std::vector<uint32_t> inputQueueIds = {1, 2};
    std::vector<uint32_t> outputQueueIds = {3, 4};
    std::shared_ptr<FlowFuncParams> flowFuncParam(
        new(std::nothrow) FlowFuncParams("pp1", inputQueueIds.size(), outputQueueIds.size(), 0, 0));
    std::shared_ptr<FlowFuncRunContext> flowFuncRunContext(
        new(std::nothrow) FlowFuncRunContext(0, flowFuncParam, nullptr));
    EXPECT_NE(flowFuncRunContext->AllocRawDataMsg(10), nullptr);
}

TEST_F(FlowFuncRunContextUTest, ToFlowMsgSuccess)
{
    auto tensor = FlowBufferFactory::AllocTensor({1, 2}, TensorDataType::DT_INT32);
    EXPECT_NE(tensor, nullptr);

    std::vector<uint32_t> inputQueueIds = {1, 2};
    std::vector<uint32_t> outputQueueIds = {3, 4};
    std::shared_ptr<FlowFuncParams> flowFuncParam(
        new(std::nothrow) FlowFuncParams("pp1", inputQueueIds.size(), outputQueueIds.size(), 0, 0));
    std::shared_ptr<FlowFuncRunContext> flowFuncRunContext(
        new(std::nothrow) FlowFuncRunContext(0, flowFuncParam, nullptr));
    auto tensor_msg = flowFuncRunContext->ToFlowMsg(tensor);
    EXPECT_NE(tensor_msg, nullptr);
    auto tensor_ptr = tensor_msg->GetTensor();
    EXPECT_NE(tensor_ptr, nullptr);
    auto tensorData = tensor_ptr->GetData();
    EXPECT_NE(tensorData, nullptr);
    auto tensorShape = tensor_ptr->GetShape();
    EXPECT_EQ(tensorShape[0], 1);
    EXPECT_EQ(tensorShape[1], 2);
}

TEST_F(FlowFuncRunContextUTest, ToFlowMsgFailed)
{
    auto tensor = FlowBufferFactory::AllocTensor({1, 2}, TensorDataType::DT_INT32);
    EXPECT_NE(tensor, nullptr);

    MOCKER(halMbufGetPrivInfo).stubs().will(returnValue((int)DRV_ERROR_PARA_ERROR));

    std::vector<uint32_t> inputQueueIds = {1, 2};
    std::vector<uint32_t> outputQueueIds = {3, 4};
    std::shared_ptr<FlowFuncParams> flowFuncParam(
        new(std::nothrow) FlowFuncParams("pp1", inputQueueIds.size(), outputQueueIds.size(), 0, 0));
    std::shared_ptr<FlowFuncRunContext> flowFuncRunContext(
        new(std::nothrow) FlowFuncRunContext(0, flowFuncParam, nullptr));
    auto tensor_msg = flowFuncRunContext->ToFlowMsg(tensor);
    EXPECT_EQ(tensor_msg, nullptr);
}
}