/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include "gtest/gtest.h"
#include "securec.h"
#include "ascend_hal.h"
#include "flow_func/mbuf_flow_msg.h"
#include "mockcpp/mockcpp.hpp"
#include "common/data_utils.h"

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
class DefaultFlowMsg : public FlowMsg {
    FlowFunc::MsgType GetMsgType() const override
    {
        return FlowFunc::MsgType::MSG_TYPE_TENSOR_DATA;
    }

    FlowFunc::Tensor *GetTensor() const override
    {
        return nullptr;
    }

    int32_t GetRetCode() const override
    {
        return 0;
    }

    void SetRetCode(int32_t ret_code) override
    {
    }

    void SetStartTime(uint64_t startTime) override
    {
    }

    uint64_t GetStartTime() const override
    {
        return 0;
    }

    void SetEndTime(uint64_t endTime) override
    {
    }

    uint64_t GetEndTime() const override
    {
        return 0;
    }

    void SetFlowFlags(uint32_t flags) override
    {
    }

    uint32_t GetFlowFlags() const override
    {
        return 0;
    }

    void SetRouteLabel(uint32_t routeLabel) override
    {
    }
};

class DefaultTensor : public Tensor {
    const std::vector<int64_t> &GetShape() const override
    {
        return shape;
    }

    TensorDataType GetDataType() const override
    {
        return TensorDataType::DT_INT32;
    }

    void *GetData() const override
    {
        return nullptr;
    }

    uint64_t GetDataSize() const override
    {
        return 0;
    }

    uint64_t GetDataBufferSize() const override
    {
        return 0;
    }

    int64_t GetElementCnt() const override
    {
        return 0;
    }

private:
    std::vector<int64_t> shape;
};
}
class MbufFlowMsgUTest : public testing::Test {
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

TEST_F(MbufFlowMsgUTest, normal_test)
{
    std::vector<int64_t> shape = {1, 2, 3};
    TensorDataType dataType = TensorDataType::DT_INT32;
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, {});
    uint64_t expectDataSize = CalcDataSize(shape, dataType);
    uint64_t expectElementCnt = CalcElementCnt(shape);
    EXPECT_NE(mbufFlowMsg, nullptr);
    auto mbufTensor = mbufFlowMsg->GetTensor();
    EXPECT_NE(mbufTensor, nullptr);
    void *data = mbufTensor->GetData();
    EXPECT_NE(data, nullptr);
    uint64_t elementCnt = mbufTensor->GetElementCnt();
    EXPECT_EQ(elementCnt, expectElementCnt);
    uint64_t data_size = mbufTensor->GetDataSize();
    EXPECT_EQ(data_size, expectDataSize);
    TensorDataType type = mbufTensor->GetDataType();
    EXPECT_EQ(type, dataType);
    auto getShape = mbufTensor->GetShape();
    EXPECT_EQ(getShape, shape);
    mbufFlowMsg->SetRetCode(FLOW_FUNC_ERR_DRV_ERROR);
    EXPECT_EQ(mbufFlowMsg->GetRetCode(), FLOW_FUNC_ERR_DRV_ERROR);
}

TEST_F(MbufFlowMsgUTest, alloc_tensor_lsit_error_test)
{
    std::vector<int64_t> shape = {1, 2, 3};
    TensorDataType dataType = TensorDataType::DT_INT32;
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocTensorListMsg({shape},
        {dataType, dataType}, 0, {}, 512);
    EXPECT_EQ(mbufFlowMsg, nullptr);
}

TEST_F(MbufFlowMsgUTest, set_data_label_test)
{
    std::vector<int64_t> shape = {1, 2, 3};
    TensorDataType dataType = TensorDataType::DT_INT32;
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, {});
    uint32_t dataLabel = 1000;
    mbufFlowMsg->SetDataLabel(dataLabel);
    std::string debugStr = mbufFlowMsg->DebugString();
    EXPECT_TRUE(debugStr.find("data_label=") != std::string::npos);
}

TEST_F(MbufFlowMsgUTest, unsupport_dim_num_over)
{
    std::vector<int64_t> shape(kMaxDimSize + 1, 2);
    TensorDataType dataType = TensorDataType::DT_FLOAT;
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, {});
    EXPECT_EQ(mbufFlowMsg, nullptr);
}

TEST_F(MbufFlowMsgUTest, unsupport_navigate_dim)
{
    std::vector<int64_t> shape = {1, -2, 3};
    TensorDataType dataType = TensorDataType::DT_INT32;
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, {});
    EXPECT_EQ(mbufFlowMsg, nullptr);
}

TEST_F(MbufFlowMsgUTest, buffer_alloc_failed)
{
    std::vector<int64_t> shape = {1, 2, 3};
    TensorDataType dataType = TensorDataType::DT_INT32;

    MOCKER(halMbufAllocEx).stubs().will(returnValue((int)DRV_ERROR_OUT_OF_MEMORY));
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, {});
    EXPECT_EQ(mbufFlowMsg, nullptr);
}

TEST_F(MbufFlowMsgUTest, halMbufSetDataLen_failed)
{
    std::vector<int64_t> shape = {1, 2, 3};
    TensorDataType dataType = TensorDataType::DT_INT32;

    MOCKER(halMbufSetDataLen).stubs().will(returnValue((int)DRV_ERROR_PARA_ERROR));
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, {});
    EXPECT_EQ(mbufFlowMsg, nullptr);
}

TEST_F(MbufFlowMsgUTest, halMbufGetBuffAddr_failed)
{
    std::vector<int64_t> shape = {1, 2, 3};
    TensorDataType dataType = TensorDataType::DT_INT32;

    MOCKER(halMbufGetBuffAddr).stubs().will(returnValue((int)DRV_ERROR_PARA_ERROR));
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, {});
    EXPECT_EQ(mbufFlowMsg, nullptr);
}

TEST_F(MbufFlowMsgUTest, halMbufGetPrivInfo_failed)
{
    std::vector<int64_t> shape = {1, 2, 3};
    TensorDataType dataType = TensorDataType::DT_INT32;

    MOCKER(halMbufGetPrivInfo).stubs().will(returnValue((int)DRV_ERROR_PARA_ERROR));
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, {});
    EXPECT_EQ(mbufFlowMsg, nullptr);
}

TEST_F(MbufFlowMsgUTest, shape_is_negative)
{
    MbufImpl *mbufImpl = new(std::nothrow)MbufImpl();
    mbufImpl->mbufSize = 100 + sizeof(RuntimeTensorDesc);
    mbufImpl->tensorDesc.dtype = static_cast<int64_t>(TensorDataType::DT_INT32);
    mbufImpl->tensorDesc.shape[0] = 1;
    mbufImpl->tensorDesc.shape[1] = -1;

    Mbuf *buf = (Mbuf *)mbufImpl;
    static auto mbufDeleter = [](Mbuf *buf) { (void)halMbufFree(buf); };
    std::shared_ptr<Mbuf> mbufPtr(buf, mbufDeleter);
    MbufFlowMsg mbufFlowMsg(mbufPtr);
    auto ret = mbufFlowMsg.Init();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ASSERT_NE(mbufFlowMsg.GetTensor(), nullptr);
    ASSERT_EQ(mbufFlowMsg.GetTensor()->GetDataSize(), 100);
}

TEST_F(MbufFlowMsgUTest, tensor_size_over_bufsize)
{
    MbufImpl *mbufImpl = new(std::nothrow)MbufImpl();
    mbufImpl->mbufSize = 100 + sizeof(RuntimeTensorDesc);
    mbufImpl->tensorDesc.dtype = static_cast<int64_t>(TensorDataType::DT_INT32);
    mbufImpl->tensorDesc.shape[0] = 1;
    mbufImpl->tensorDesc.shape[1] = 1000;

    Mbuf *buf = (Mbuf *)mbufImpl;
    static auto mbufDeleter = [](Mbuf *buf) { (void)halMbufFree(buf); };
    std::shared_ptr<Mbuf> mbufPtr(buf, mbufDeleter);
    MbufFlowMsg mbufFlowMsg(mbufPtr);
    auto ret = mbufFlowMsg.Init();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    // use small size
    EXPECT_EQ(mbufFlowMsg.GetTensor()->GetDataSize(), 100);
}

TEST_F(MbufFlowMsgUTest, tensor_size_less_bufsize)
{
    uint64_t mbufDataSize = 100;
    MbufImpl *mbufImpl = new(std::nothrow)MbufImpl();
    mbufImpl->mbufSize = mbufDataSize + sizeof(RuntimeTensorDesc);
    mbufImpl->tensorDesc.dtype = static_cast<int64_t>(TensorDataType::DT_INT32);
    mbufImpl->tensorDesc.shape[0] = 2;
    mbufImpl->tensorDesc.shape[1] = 2;
    mbufImpl->tensorDesc.shape[2] = 3;

    Mbuf *buf = (Mbuf *)mbufImpl;
    static auto mbufDeleter = [](Mbuf *buf) { (void)halMbufFree(buf); };
    std::shared_ptr<Mbuf> mbufPtr(buf, mbufDeleter);
    MbufFlowMsg mbufFlowMsg(mbufPtr);
    auto ret = mbufFlowMsg.Init();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    uint64_t expectDataSize = CalcDataSize({2, 3}, TensorDataType::DT_INT32);
    // tensor size less buf size, will set data size to real tensor size
    EXPECT_EQ(mbufFlowMsg.GetTensor()->GetDataSize(), expectDataSize);
}

TEST_F(MbufFlowMsgUTest, retCode_not_zero)
{
    MbufImpl *mbufImpl = new(std::nothrow)MbufImpl();
    mbufImpl->headMsg.ret_code = FLOW_FUNC_ERR_PARAM_INVALID;
    Mbuf *buf = (Mbuf *)mbufImpl;
    static auto mbufDeleter = [](Mbuf *buf) { (void)halMbufFree(buf); };
    std::shared_ptr<Mbuf> mbufPtr(buf, mbufDeleter);
    MbufFlowMsg mbufFlowMsg(mbufPtr);
    auto ret = mbufFlowMsg.Init();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    auto tensorData = mbufFlowMsg.GetTensor();
    EXPECT_NE(tensorData, nullptr);
    EXPECT_EQ(mbufFlowMsg.GetRetCode(), FLOW_FUNC_ERR_PARAM_INVALID);
}

TEST_F(MbufFlowMsgUTest, AllocTensor_success)
{
    auto tensor = FlowBufferFactory::AllocTensor({1, 2}, TensorDataType::DT_INT32);
    EXPECT_NE(tensor, nullptr);
    auto tensorData = tensor->GetData();
    EXPECT_NE(tensorData, nullptr);
    auto tensorShape = tensor->GetShape();
    EXPECT_EQ(tensorShape[0], 1);
    EXPECT_EQ(tensorShape[1], 2);
}

TEST_F(MbufFlowMsgUTest, AllocTensor_failed)
{
    MOCKER(halMbufGetPrivInfo).stubs().will(returnValue((int)DRV_ERROR_PARA_ERROR));
    auto tensor = FlowBufferFactory::AllocTensor({1, 2}, TensorDataType::DT_INT32);
    EXPECT_EQ(tensor, nullptr);
}

TEST_F(MbufFlowMsgUTest, AllocRawDataMsg_param_check)
{
    int64_t rawDataSize = -1;
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocRawDataMsg(rawDataSize, 0);
    EXPECT_EQ(mbufFlowMsg, nullptr);
}

TEST_F(MbufFlowMsgUTest, AllocRawDataMsg_success)
{
    uint32_t rawDataSize = 100;
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocRawDataMsg(rawDataSize, 0);
    EXPECT_NE(mbufFlowMsg, nullptr);
    auto tensorData = mbufFlowMsg->GetTensor();
    EXPECT_EQ(tensorData, nullptr);
    const auto &mbufInfo = mbufFlowMsg->GetMbufInfo();
    EXPECT_NE(mbufInfo.mbuf_addr, nullptr);
    EXPECT_EQ(mbufInfo.mbuf_len, rawDataSize);
    EXPECT_NE(mbufInfo.head_buf, nullptr);
    EXPECT_EQ(mbufInfo.head_buf_len, sizeof(MbufImpl::reserveHead) + sizeof(MbufImpl::headMsg));
}

TEST_F(MbufFlowMsgUTest, AllocAndGetRawDataMsg_success)
{
    uint32_t rawDataSize = 100;
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocRawDataMsg(rawDataSize, 0);
    EXPECT_NE(mbufFlowMsg, nullptr);
    auto tensorData = mbufFlowMsg->GetTensor();
    EXPECT_EQ(tensorData, nullptr);
    void *dataPtr = nullptr;
    uint64_t dataLen = 0UL;
    EXPECT_EQ(mbufFlowMsg->GetRawData(dataPtr, dataLen), FLOW_FUNC_SUCCESS);
    EXPECT_NE(dataPtr, nullptr);
    EXPECT_EQ(dataLen, rawDataSize);
}

TEST_F(MbufFlowMsgUTest, raw_data_msg_init_success)
{
    uint32_t rawDataSize = 100;
    MbufImpl *mbufImpl = new(std::nothrow)MbufImpl();
    mbufImpl->mbufSize = rawDataSize;
    mbufImpl->headMsg.msg_type = static_cast<uint16_t>(MsgType::MSG_TYPE_RAW_MSG);
    Mbuf *buf = (Mbuf *)mbufImpl;
    static auto mbufDeleter = [](Mbuf *buf) { (void)halMbufFree(buf); };
    std::shared_ptr<Mbuf> mbufPtr(buf, mbufDeleter);
    MbufFlowMsg mbufFlowMsg(mbufPtr);
    auto ret = mbufFlowMsg.Init();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    auto tensorData = mbufFlowMsg.GetTensor();
    EXPECT_EQ(tensorData, nullptr);
    const auto &mbufInfo = mbufFlowMsg.GetMbufInfo();
    EXPECT_NE(mbufInfo.mbuf_addr, nullptr);
    EXPECT_EQ(mbufInfo.mbuf_len, rawDataSize);
    EXPECT_NE(mbufInfo.head_buf, nullptr);
    EXPECT_EQ(mbufInfo.head_buf_len, sizeof(MbufImpl::reserveHead) + sizeof(MbufImpl::headMsg));
}

TEST_F(MbufFlowMsgUTest, tensor_list_init_len_invalid)
{
    MbufImpl *mbufImpl = new(std::nothrow)MbufImpl();
    mbufImpl->headMsg.ret_code = FLOW_FUNC_SUCCESS;
    mbufImpl->headMsg.msg_type = static_cast<uint16_t>(MsgType::MSG_TYPE_TENSOR_LIST);
    mbufImpl->mbufSize = 1;
    Mbuf *buf = (Mbuf *)mbufImpl;
    static auto mbufDeleter = [](Mbuf *buf) { (void)halMbufFree(buf); };
    std::shared_ptr<Mbuf> mbufPtr(buf, mbufDeleter);
    MbufFlowMsg mbufFlowMsg(mbufPtr);
    auto ret = mbufFlowMsg.Init();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
}

TEST_F(MbufFlowMsgUTest, tensor_list_init_success)
{
    MbufImpl *mbufImpl = new(std::nothrow)MbufImpl();
    mbufImpl->headMsg.ret_code = FLOW_FUNC_SUCCESS;
    mbufImpl->headMsg.msg_type = static_cast<uint16_t>(MsgType::MSG_TYPE_TENSOR_LIST);
    // algin size 64. real size 16 and 32
    // rtd(2*2)+64+rtd(4*2)+64
    mbufImpl->mbufSize = 64 + sizeof(RuntimeTensorDesc) + 64 + sizeof(RuntimeTensorDesc);
    mbufImpl->tensorDesc.dtype = static_cast<int64_t>(TensorDataType::DT_INT32);
    mbufImpl->tensorDesc.shape[0] = 2;
    mbufImpl->tensorDesc.shape[1] = 2;
    mbufImpl->tensorDesc.shape[2] = 2;
    mbufImpl->tensorDesc.data_size = 64;
    auto *rtd = reinterpret_cast<RuntimeTensorDesc *>(&(mbufImpl->data[64]));
    rtd->dtype = static_cast<int64_t>(TensorDataType::DT_INT32);
    rtd->shape[0] = 2;
    rtd->shape[1] = 4;
    rtd->shape[2] = 2;
    rtd->data_size = 64;
    Mbuf *buf = (Mbuf *)mbufImpl;
    static auto mbufDeleter = [](Mbuf *buf) { (void)halMbufFree(buf); };
    std::shared_ptr<Mbuf> mbufPtr(buf, mbufDeleter);
    MbufFlowMsg mbufFlowMsg(mbufPtr);
    auto ret = mbufFlowMsg.Init();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    auto tensorList = mbufFlowMsg.GetTensorList();
    EXPECT_EQ(tensorList.size(), 2);
    EXPECT_EQ(tensorList[0]->GetShape().size(), 2);
    std::vector<int64_t> shape1 = {2, 2};
    EXPECT_EQ(tensorList[0]->GetShape(), shape1);
    EXPECT_EQ(tensorList[0]->GetDataSize(), 16);
    EXPECT_EQ(reinterpret_cast<MbufTensor *>(tensorList[0])->GetDataBufferSize(), 64);
    EXPECT_EQ(tensorList[1]->GetShape().size(), 2);
    std::vector<int64_t> shape2 = {4, 2};
    EXPECT_EQ(tensorList[1]->GetShape(), shape2);
    EXPECT_EQ(tensorList[1]->GetDataSize(), 32);
    EXPECT_EQ(reinterpret_cast<MbufTensor *>(tensorList[1])->GetDataBufferSize(), 64);
}

TEST_F(MbufFlowMsgUTest, tensor_list_init_overflow1)
{
    MbufImpl *mbufImpl = new(std::nothrow)MbufImpl();
    mbufImpl->headMsg.ret_code = FLOW_FUNC_SUCCESS;
    mbufImpl->headMsg.msg_type = static_cast<uint16_t>(MsgType::MSG_TYPE_TENSOR_LIST);
    // algin size 64. real size 16 and 32
    // rtd(2*2)+64+rtd(4*2)+64
    mbufImpl->mbufSize = 64 + sizeof(RuntimeTensorDesc) + 64 + sizeof(RuntimeTensorDesc);
    mbufImpl->tensorDesc.dtype = static_cast<int64_t>(TensorDataType::DT_INT32);
    mbufImpl->tensorDesc.shape[0] = 2;
    mbufImpl->tensorDesc.shape[1] = 2;
    mbufImpl->tensorDesc.shape[2] = 2;
    mbufImpl->tensorDesc.data_size = 64;
    auto *rtd = reinterpret_cast<RuntimeTensorDesc *>(&(mbufImpl->data[64]));
    rtd->dtype = static_cast<int64_t>(TensorDataType::DT_INT32);
    rtd->shape[0] = 2;
    rtd->shape[1] = 4;
    rtd->shape[2] = 2;
    rtd->data_size = UINT64_MAX - 1;
    Mbuf *buf = (Mbuf *)mbufImpl;
    static auto mbufDeleter = [](Mbuf *buf) { (void)halMbufFree(buf); };
    std::shared_ptr<Mbuf> mbufPtr(buf, mbufDeleter);
    MbufFlowMsg mbufFlowMsg(mbufPtr);
    auto ret = mbufFlowMsg.Init();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    auto tensorList = mbufFlowMsg.GetTensorList();
    EXPECT_EQ(tensorList.size(), 1);
    EXPECT_EQ(tensorList[0]->GetShape().size(), 2);
    std::vector<int64_t> shape1 = {2, 2};
    EXPECT_EQ(tensorList[0]->GetShape(), shape1);
    EXPECT_EQ(tensorList[0]->GetDataSize(), 16);
    EXPECT_EQ(reinterpret_cast<MbufTensor *>(tensorList[0])->GetDataBufferSize(), 64);
}

TEST_F(MbufFlowMsgUTest, tensor_list_init_overflow2)
{
    MbufImpl *mbufImpl = new(std::nothrow)MbufImpl();
    mbufImpl->headMsg.ret_code = FLOW_FUNC_SUCCESS;
    mbufImpl->headMsg.msg_type = static_cast<uint16_t>(MsgType::MSG_TYPE_TENSOR_LIST);
    // algin size 64. real size 16 and 32
    // rtd(2*2)+64+rtd(4*2)+64
    mbufImpl->mbufSize = 64 + sizeof(RuntimeTensorDesc) + 64 + sizeof(RuntimeTensorDesc);
    mbufImpl->tensorDesc.dtype = static_cast<int64_t>(TensorDataType::DT_INT32);
    mbufImpl->tensorDesc.shape[0] = 2;
    mbufImpl->tensorDesc.shape[1] = 2;
    mbufImpl->tensorDesc.shape[2] = 2;
    mbufImpl->tensorDesc.data_size = UINT64_MAX - 1024;
    auto *rtd = reinterpret_cast<RuntimeTensorDesc *>(&(mbufImpl->data[64]));
    rtd->dtype = static_cast<int64_t>(TensorDataType::DT_INT32);
    rtd->shape[0] = 2;
    rtd->shape[1] = 4;
    rtd->shape[2] = 2;
    rtd->data_size = UINT64_MAX - 1;
    Mbuf *buf = (Mbuf *)mbufImpl;
    static auto mbufDeleter = [](Mbuf *buf) { (void)halMbufFree(buf); };
    std::shared_ptr<Mbuf> mbufPtr(buf, mbufDeleter);
    MbufFlowMsg mbufFlowMsg(mbufPtr);
    auto ret = mbufFlowMsg.Init();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    auto tensorList = mbufFlowMsg.GetTensorList();
    EXPECT_EQ(tensorList.size(), 0);
}

TEST_F(MbufFlowMsgUTest, default_get_trans_id)
{
    DefaultFlowMsg defaultFlowMsg;
    EXPECT_EQ(defaultFlowMsg.GetTransactionId(), UINT64_MAX);
}

TEST_F(MbufFlowMsgUTest, default_get_tensor_list)
{
    DefaultFlowMsg defaultFlowMsg;
    EXPECT_EQ(defaultFlowMsg.GetTensorList().empty(), true);
}

TEST_F(MbufFlowMsgUTest, default_get_raw_data)
{
    DefaultFlowMsg defaultFlowMsg;
    void * data;
    uint64_t len = 0;
    EXPECT_EQ(defaultFlowMsg.GetRawData(data, len), FLOW_FUNC_ERR_NOT_SUPPORT);
}

TEST_F(MbufFlowMsgUTest, default_Reshape)
{
    DefaultTensor defaultTensor;
    EXPECT_EQ(defaultTensor.Reshape({1, 2, 3}), FLOW_FUNC_ERR_NOT_SUPPORT);
}

TEST_F(MbufFlowMsgUTest, Reshape_success)
{
    std::vector<int64_t> shape = {1, 2, 9};
    TensorDataType dataType = TensorDataType::DT_INT32;
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, {});
    std::vector<int64_t> newShape1 = {9, 2, 1};
    EXPECT_EQ(mbufFlowMsg->GetTensor()->Reshape(newShape1), FLOW_FUNC_SUCCESS);
    EXPECT_EQ(mbufFlowMsg->GetTensor()->GetShape(), newShape1);
    std::vector<int64_t> newShape2 = {18};
    EXPECT_EQ(mbufFlowMsg->GetTensor()->Reshape(newShape2), FLOW_FUNC_SUCCESS);
    EXPECT_EQ(mbufFlowMsg->GetTensor()->GetShape(), newShape2);
    std::vector<int64_t> newShape3 = {2, 3, 1, 3};
    EXPECT_EQ(mbufFlowMsg->GetTensor()->Reshape(newShape3), FLOW_FUNC_SUCCESS);
    EXPECT_EQ(mbufFlowMsg->GetTensor()->GetShape(), newShape3);

    std::vector<int64_t> newShape4 = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                                      1, 2, 3, 1, 3};
    EXPECT_EQ(mbufFlowMsg->GetTensor()->Reshape(newShape4), FLOW_FUNC_SUCCESS);
    EXPECT_EQ(mbufFlowMsg->GetTensor()->GetShape(), newShape4);
}

TEST_F(MbufFlowMsgUTest, Reshape_Failed_as_over_max_dims)
{
    std::vector<int64_t> shape = {1, 2, 9};
    TensorDataType dataType = TensorDataType::DT_INT32;
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, {});
    std::vector<int64_t> overMaxDimsShape = {3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                                             1, 1, 1, 1, 1, 1, 1, 3};
    EXPECT_NE(mbufFlowMsg->GetTensor()->Reshape(overMaxDimsShape), FLOW_FUNC_SUCCESS);
    // shape not change
    EXPECT_EQ(mbufFlowMsg->GetTensor()->GetShape(), shape);
}

TEST_F(MbufFlowMsgUTest, Reshape_Failed_as_element_not_same)
{
    std::vector<int64_t> shape = {1, 2, 9};
    TensorDataType dataType = TensorDataType::DT_INT32;
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, {});
    std::vector<int64_t> smallerShape = {3, 2};
    EXPECT_NE(mbufFlowMsg->GetTensor()->Reshape(smallerShape), FLOW_FUNC_SUCCESS);
    std::vector<int64_t> largerShape = {3, 2, 3, 3};
    EXPECT_NE(mbufFlowMsg->GetTensor()->Reshape(largerShape), FLOW_FUNC_SUCCESS);
    // shape not change
    EXPECT_EQ(mbufFlowMsg->GetTensor()->GetShape(), shape);
}

TEST_F(MbufFlowMsgUTest, Reshape_Failed_as_dim_negative)
{
    std::vector<int64_t> shape = {1, 2, 9};
    TensorDataType dataType = TensorDataType::DT_INT32;
    std::shared_ptr<MbufFlowMsg> mbufFlowMsg = MbufFlowMsg::AllocTensorMsg(shape, dataType, 0, {});
    std::vector<int64_t> smallerShape = {3, -2, -3};
    EXPECT_NE(mbufFlowMsg->GetTensor()->Reshape(smallerShape), FLOW_FUNC_SUCCESS);
    // shape not change
    EXPECT_EQ(mbufFlowMsg->GetTensor()->GetShape(), shape);
}
}