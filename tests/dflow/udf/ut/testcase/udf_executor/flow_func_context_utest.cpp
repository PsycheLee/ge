/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include "gtest/gtest.h"
#include "securec.h"
#include "ascend_hal.h"

#define private public

#include "flow_func/flow_func_context.h"
#include "flow_func/flow_func_run_context.h"
#undef private
#include "flow_func/flow_func_params.h"
#include "flow_func/flow_func_run_context.h"

#include "mmpa/mmpa_api.h"
#include "mockcpp/mockcpp.hpp"
#include "execute/flow_model_impl.h"
#include "model/attr_value_impl.h"
#include "utils/udf_test_helper.h"
#include "dlog_pub.h"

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

class DefaultMetaRunContext : public MetaRunContext {
public:
    std::shared_ptr<FlowMsg> AllocTensorMsg(const std::vector<int64_t> &shape, TensorDataType dataType) override
    {
        return std::shared_ptr<FlowMsg>(nullptr);
    }

    std::shared_ptr<FlowMsg> AllocEmptyDataMsg(MsgType msgType) override
    {
        return std::shared_ptr<FlowMsg>(nullptr);
    }

    int32_t SetOutput(uint32_t outIdx, std::shared_ptr<FlowMsg> outMsg) override
    {
        return 0;
    }

    int32_t RunFlowModel(const char *modelKey, const std::vector<std::shared_ptr<FlowMsg>> &inputMsgs,
        std::vector<std::shared_ptr<FlowMsg>> &outputMsgs, int32_t timeout) override
    {
        return 0;
    }

    int32_t GetUserData(void *data, size_t size, size_t offset = 0U) const override
    {
        return 0;
    }

    int32_t SetOutput(uint32_t outIdx, std::shared_ptr<FlowMsg> outMsg, const OutOptions &options) override
    {
        return 0;
    }

    int32_t SetMultiOutputs(uint32_t outIdx, const std::vector<std::shared_ptr<FlowMsg>> &outMsgs,
        const OutOptions &options) override
    {
        return 0;
    }
};

class DefaultMetaParams : public MetaParams {
public:
    const char *GetName() const override
    {
        return nullptr;
    }

    std::shared_ptr<const AttrValue> GetAttr(const char *attrName) const override
    {
        return std::shared_ptr<const AttrValue>(nullptr);
    }

    size_t GetInputNum() const override
    {
        return 0;
    }

    size_t GetOutputNum() const override
    {
        return 0;
    }

    const char *GetWorkPath() const override
    {
        return nullptr;
    }

    int32_t GetRunningDeviceId() const override
    {
        return 0;
    }
};
}
class FlowFuncContextUTest : public testing::Test {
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

TEST_F(FlowFuncContextUTest, DefaultTest)
{
    DefaultMetaRunContext defaultContext;
    // void method, for cover
    auto ret = defaultContext.AllocRawDataMsg(1, 1);
    EXPECT_EQ(ret, nullptr);
    DefaultMetaParams defaultParams;
    auto insId = defaultParams.GetRunningInstanceId();
    EXPECT_EQ(insId, -1);
    auto insNum = defaultParams.GetRunningInstanceNum();
    EXPECT_EQ(insNum, -1);
}

TEST_F(FlowFuncContextUTest, flow_func_normal)
{
    std::string libPath = "/xxx";
    std::string workPath = "workpath0";
    std::vector<uint32_t> inputQueueIds = {1, 2};
    std::vector<uint32_t> outputQueueIds = {3, 4};
    std::shared_ptr<FlowFuncParams> flowFuncParam(
        new(std::nothrow) FlowFuncParams("pp1", inputQueueIds.size(), outputQueueIds.size(), 0, 0));
    flowFuncParam->SetLibPath(libPath);
    flowFuncParam->SetWorkPath(workPath);

    std::shared_ptr<FlowFuncRunContext> flowFuncRunContext(
        new (std::nothrow) FlowFuncRunContext(0, flowFuncParam, nullptr));
    FlowFuncContext context(flowFuncParam, flowFuncRunContext);
    EXPECT_EQ(context.GetInputNum(), 2);
    EXPECT_EQ(context.GetOutputNum(), 2);
    EXPECT_EQ(context.GetWorkPath(), workPath);
}

TEST_F(FlowFuncContextUTest, with_invoked_model)
{
    std::string flowFuncName = "flow_func_for_ut_normal";
    std::string libPath = "/xxx";
    auto inputQueueIds = UdfTestHelper::CreateQueueDevInfos({1});
    auto outputQueueIds = UdfTestHelper::CreateQueueDevInfos({2});
    std::unique_ptr<FlowModelImpl> impl(new(std::nothrow)FlowModelImpl(inputQueueIds, outputQueueIds));
    std::shared_ptr<FlowFuncParams> flowFuncParam(
        new(std::nothrow) FlowFuncParams("pp1", 1, 1, 0, 0));
    flowFuncParam->AddFlowModel("model_key", std::move(impl));

    std::shared_ptr<FlowFuncRunContext> flowFuncRunContext(
        new (std::nothrow) FlowFuncRunContext(0, flowFuncParam, nullptr));
    FlowFuncContext context(flowFuncParam, flowFuncRunContext);

    std::vector<std::shared_ptr<FlowMsg>> outputMsgs;
    auto ret = context.RunFlowModel(nullptr, {}, outputMsgs, 1000);
    EXPECT_NE(ret, FLOW_FUNC_SUCCESS);
    ret = context.RunFlowModel("ss", {}, outputMsgs, 1000);
    EXPECT_NE(ret, FLOW_FUNC_SUCCESS);
    ret = context.RunFlowModel("model_key", {}, outputMsgs, 1000);
    EXPECT_NE(ret, FLOW_FUNC_SUCCESS);
}

TEST_F(FlowFuncContextUTest, GetRunningDeviceId)
{
    std::shared_ptr<FlowFuncParams> flowFuncParam(new (std::nothrow) FlowFuncParams("pp1", 1, 1, 0, 0));
    std::shared_ptr<FlowFuncRunContext> flowFuncRunContext(
        new (std::nothrow) FlowFuncRunContext(0, flowFuncParam, nullptr));
    FlowFuncContext context(flowFuncParam, flowFuncRunContext);
    EXPECT_EQ(context.GetRunningDeviceId(), 0);
    std::shared_ptr<FlowFuncParams> flowFuncParam1(new (std::nothrow) FlowFuncParams("pp1", 1, 1, 10, 0));
    FlowFuncContext context1(flowFuncParam1, flowFuncRunContext);
    EXPECT_EQ(context1.GetRunningDeviceId(), 10);
}

TEST_F(FlowFuncContextUTest, FlowFuncParamInitBalanceScatterAttr)
{
    std::shared_ptr<FlowFuncParams> flowFuncParam(new (std::nothrow) FlowFuncParams("pp1", 1, 1, 0, 0));
    ff::udf::AttrValue balanceAttr;
    balanceAttr.set_b(true);
    auto attrImpl = std::make_shared<AttrValueImpl>(balanceAttr);
    std::map<std::string, std::shared_ptr<const AttrValue>> attrMap;
    attrMap.emplace("_balance_scatter", attrImpl);
    flowFuncParam->SetAttrMap(attrMap);
    int32_t ret = flowFuncParam->Init();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    EXPECT_TRUE(flowFuncParam->IsBalanceScatter());
    EXPECT_FALSE(flowFuncParam->IsBalanceGather());
}

TEST_F(FlowFuncContextUTest, RaiseExceptionSucc)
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
    std::shared_ptr<FlowFuncRunContext> flowFuncRunContext(
        new(std::nothrow) FlowFuncRunContext(0, flowFuncParam, nullptr, 0));
    flowFuncRunContext->SetInputMbufHead(info);
    FlowFuncContext context(flowFuncParam, flowFuncRunContext);
    MOCKER(halEschedSubmitEvent).stubs().will(returnValue(DRV_ERROR_NONE));
    context.RaiseException(1000, 2);
    EXPECT_EQ(static_cast<FlowFuncRunContext *>(context.run_context_.get())->trans_id_to_exception_raised_.size(), 1);
}

TEST_F(FlowFuncContextUTest, GetExceptionEmpty)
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
    std::shared_ptr<FlowFuncRunContext> flowFuncRunContext(
        new(std::nothrow) FlowFuncRunContext(0, flowFuncParam, nullptr, 0));
    flowFuncRunContext->SetInputMbufHead(info);
    FlowFuncContext context(flowFuncParam, flowFuncRunContext);
    int32_t expCode;
    uint64_t userContextId;
    EXPECT_EQ(context.GetException(expCode, userContextId), false);
}

TEST_F(FlowFuncContextUTest, FlowFuncParamInitBalanceGatherAttr)
{
    std::shared_ptr<FlowFuncParams> flowFuncParam(new (std::nothrow) FlowFuncParams("pp1", 1, 1, 0, 0));
    ff::udf::AttrValue balanceAttr;
    balanceAttr.set_b(true);
    auto attrImpl = std::make_shared<AttrValueImpl>(balanceAttr);
    std::map<std::string, std::shared_ptr<const AttrValue>> attrMap;
    attrMap.emplace("_balance_gather", attrImpl);
    flowFuncParam->SetAttrMap(attrMap);
    int32_t ret = flowFuncParam->Init();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    EXPECT_FALSE(flowFuncParam->IsBalanceScatter());
    EXPECT_TRUE(flowFuncParam->IsBalanceGather());
}

TEST_F(FlowFuncContextUTest, FlowFuncParamInitBalanceAttrBothSet)
{
    std::shared_ptr<FlowFuncParams> flowFuncParam(new (std::nothrow) FlowFuncParams("pp1", 1, 1, 0, 0));
    ff::udf::AttrValue balanceScatterAttr;
    balanceScatterAttr.set_b(true);
    auto attrImpl = std::make_shared<AttrValueImpl>(balanceScatterAttr);
    std::map<std::string, std::shared_ptr<const AttrValue>> attrMap;
    attrMap.emplace("_balance_scatter", attrImpl);
    attrMap.emplace("_balance_gather", attrImpl);
    flowFuncParam->SetAttrMap(attrMap);
    int32_t ret = flowFuncParam->Init();
    EXPECT_NE(ret, FLOW_FUNC_SUCCESS);
}

TEST_F(FlowFuncContextUTest, SetOutputWithBalanceOptionsScatter)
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
    std::shared_ptr<FlowFuncRunContext> flowFuncRunContext(
        new (std::nothrow) FlowFuncRunContext(0, flowFuncParam, callbackFunc));
    FlowFuncContext context(flowFuncParam, flowFuncRunContext);
    auto msg = context.AllocTensorMsg({2, 2}, TensorDataType::DT_INT32);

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

    int32_t ret = context.SetOutput(0, msg, options);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    auto mbufMsg = std::dynamic_pointer_cast<MbufFlowMsg>(outMsg);
    const auto &mbugInfo = mbufMsg->GetMbufInfo();
    auto head_buf = static_cast<const char *>(mbugInfo.head_buf) + mbugInfo.head_buf_len - sizeof(MbufHeadMsg);
    const auto *headMsg = reinterpret_cast<const MbufHeadMsg *>(head_buf);
    EXPECT_EQ(headMsg->data_label, posRow * weight.colNum + posCol + 1);
    EXPECT_EQ(headMsg->route_label, posRow * weight.colNum + posCol + 1);
}

TEST_F(FlowFuncContextUTest, SetMultiOutput)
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
    std::shared_ptr<FlowFuncRunContext> flowFuncRunContext(
        new (std::nothrow) FlowFuncRunContext(0, flowFuncParam, callbackFunc));
    FlowFuncContext context(flowFuncParam, flowFuncRunContext);
    auto msg1 = context.AllocTensorMsg({2, 2}, TensorDataType::DT_INT32);
    auto msg2 = context.AllocTensorMsg({2, 2}, TensorDataType::DT_INT32);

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

    int32_t ret = context.SetMultiOutputs(0, {msg1, msg2}, options);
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

TEST_F(FlowFuncContextUTest, AllocTensorMsgWithAlign_RANGE_CHECK)
{
    std::vector<uint32_t> inputQueueIds = {1, 2};
    std::vector<uint32_t> outputQueueIds = {3, 4};
    std::shared_ptr<FlowFuncParams> flowFuncParam(
        new(std::nothrow) FlowFuncParams("pp1", inputQueueIds.size(), outputQueueIds.size(), 0, 0));
    std::shared_ptr<FlowFuncRunContext> flowFuncRunContext(
        new(std::nothrow) FlowFuncRunContext(0, flowFuncParam, nullptr));
    FlowFuncContext context(flowFuncParam, flowFuncRunContext);
    EXPECT_EQ(flowFuncRunContext->AllocTensorMsgWithAlign({1, 2, 3}, TensorDataType::DT_FLOAT, 16), nullptr);
    EXPECT_NE(flowFuncRunContext->AllocTensorMsgWithAlign({1, 2, 3}, TensorDataType::DT_FLOAT, 256), nullptr);
}
}  // namespace FlowFunc