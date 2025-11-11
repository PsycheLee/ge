/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include <list>
#include <condition_variable>
#include "gtest/gtest.h"
#include "mockcpp/mockcpp.hpp"
#include "utils/udf_utils.h"
#include "stub/udf_stub.h"
#include "common/data_utils.h"
#include "execute/flow_func_executor.h"
#include "model/flow_func_model.h"
#include "securec.h"
#include "config/global_config.h"

namespace FlowFunc {
class CountBatchFlowFuncSTest : public testing::Test {
protected:
    virtual void SetUp()
    {
        ClearStubEschedEvents();
        CreateModelDir();
        reqQueueId = CreateQueue();
        rspQueueId = CreateQueue();
        GlobalConfig::Instance().SetMessageQueueIds(reqQueueId, rspQueueId);
    }

    virtual void TearDown()
    {
        DeleteModelDir();
        for (auto qid : recordQueueIds) {
            DestroyQueue(qid);
        }
        recordQueueIds.clear();
        DestroyQueue(reqQueueId);
        DestroyQueue(rspQueueId);
        GlobalMockObject::verify();
        GlobalConfig::Instance().SetMessageQueueIds(UINT32_MAX, UINT32_MAX);
        ClearStubEschedEvents();
    }

    std::string CreateOnlyOneBatchModel(std::vector<uint32_t> &inputsQid, std::vector<uint32_t> &outputsQid,
        const std::map<std::string, ff::udf::AttrValue> &attrs)
    {
        ff::udf::UdfModelDef modelDef;
        CreateUdfModel(modelDef, "_BuiltIn_CountBatch", __FILE__, {});
        auto udfDef = modelDef.mutable_udf_def(0);

        auto protoAttrs = udfDef->mutable_attrs();
        for (const auto &attr : attrs) {
            protoAttrs->insert({attr.first, attr.second});
        }
        auto protoPath = WriteProto(modelDef, "CountBatchFlowFuncSt.pb");
        ff::deployer::ExecutorRequest_BatchLoadModelMessage batchLoadModelReq;
        for (size_t i = 0; i < inputsQid.size(); ++i) {
            inputsQid[i] = CreateQueue();
        }
        recordQueueIds.insert(recordQueueIds.end(), inputsQid.begin(), inputsQid.end());
        for (size_t i = 0; i < outputsQid.size(); ++i) {
            outputsQid[i] = CreateQueue();
        }
        recordQueueIds.insert(recordQueueIds.end(), outputsQid.begin(), outputsQid.end());
        AddModelToBatchModel(batchLoadModelReq, protoPath, inputsQid, outputsQid);
        return WriteProto(batchLoadModelReq, "batchModels.pb");
    }
    void CreateCountBatchAttr(int64_t batchSize, int64_t timeout, bool padding, int64_t slideStride,
        std::map<std::string, ff::udf::AttrValue> &attrs)
    {
        ff::udf::AttrValue batchSizeVal;
        batchSizeVal.set_i(batchSize);
        attrs["batch_size"] = batchSizeVal;
        if (timeout >= -1) {
            ff::udf::AttrValue timeoutVal;
            timeoutVal.set_i(timeout);
            attrs["timeout"] = timeoutVal;
        }

        ff::udf::AttrValue paddingVal;
        paddingVal.set_b(padding);
        attrs["padding"] = paddingVal;
        if (slideStride >= 0) {
            ff::udf::AttrValue slideStrideVal;
            slideStrideVal.set_i(slideStride);
            attrs["slide_stride"] = slideStrideVal;
        }
        return;
    }

protected:
    std::vector<uint32_t> recordQueueIds;
    uint32_t reqQueueId;
    uint32_t rspQueueId;
};

TEST_F(CountBatchFlowFuncSTest, abnormal_test_with_no_batchsize)
{
    int32_t inOutNum = 2;
    std::vector<uint32_t> inputsQid(inOutNum, 0);
    std::vector<uint32_t> outputsQid(inOutNum, 0);
    std::map<std::string, ff::udf::AttrValue> attrs;
    std::string batchModelPath = CreateOnlyOneBatchModel(inputsQid, outputsQid, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    executor.Stop();
    executor.WaitForStop();
}

TEST_F(CountBatchFlowFuncSTest, abnormal_test_with_invalid_timeout_attr)
{
    int32_t inOutNum = 2;
    std::vector<uint32_t> inputsQid(inOutNum, 0);
    std::vector<uint32_t> outputsQid(inOutNum, 0);
    std::map<std::string, ff::udf::AttrValue> attrs;
    ff::udf::AttrValue batchSizeVal;
    batchSizeVal.set_i(100);
    attrs["batch_size"] = batchSizeVal;
    ff::udf::AttrValue timeoutVal;
    timeoutVal.set_i(20);
    attrs["timeout"] = timeoutVal;
    std::string batchModelPath = CreateOnlyOneBatchModel(inputsQid, outputsQid, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    executor.Stop();
    executor.WaitForStop();
}

TEST_F(CountBatchFlowFuncSTest, abnormal_test_with_no_timeout)
{
    int32_t inOutNum = 2;
    std::vector<uint32_t> inputsQid(inOutNum, 0);
    std::vector<uint32_t> outputsQid(inOutNum, 0);
    std::map<std::string, ff::udf::AttrValue> attrs;
    ff::udf::AttrValue batchSizeVal;
    batchSizeVal.set_i(200);
    attrs["batch_size"] = batchSizeVal;
    std::string batchModelPath = CreateOnlyOneBatchModel(inputsQid, outputsQid, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    executor.Stop();
    executor.WaitForStop();
}

TEST_F(CountBatchFlowFuncSTest, abnormal_test_invalid_timeout)
{
    int32_t inOutNum = 2;
    std::vector<uint32_t> inputsQid(inOutNum, 0);
    std::vector<uint32_t> outputsQid(inOutNum, 0);
    FlowFuncExecutor executor;
    std::map<std::string, ff::udf::AttrValue> attrs;
    // invalid timeout
    CreateCountBatchAttr(3, -1, false, 0, attrs);
    std::string batchModelPath = CreateOnlyOneBatchModel(inputsQid, outputsQid, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    executor.Stop();
    executor.WaitForStop();
}

TEST_F(CountBatchFlowFuncSTest, abnormal_test_no_slide_stride_attr)
{
    int32_t inOutNum = 2;
    std::vector<uint32_t> inputsQid(inOutNum, 0);
    std::vector<uint32_t> outputsQid(inOutNum, 0);
    FlowFuncExecutor executor;
    // no slide_stride attr
    std::map<std::string, ff::udf::AttrValue> attrs;
    CreateCountBatchAttr(3, 3, false, -2, attrs);
    std::string batchModelPath = CreateOnlyOneBatchModel(inputsQid, outputsQid, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    executor.Stop();
    executor.WaitForStop();
}

TEST_F(CountBatchFlowFuncSTest, abnormal_test_with_input_null)
{
    dlog_setlevel(0, DLOG_INFO, 1);
    int32_t inOutNum = 2;
    std::vector<uint32_t> inputsQid(inOutNum, 0);
    std::vector<uint32_t> outputsQid(inOutNum, 0);
    std::map<std::string, ff::udf::AttrValue> attrs;
    CreateCountBatchAttr(3, 0, false, 0, attrs);
    std::string batchModelPath = CreateOnlyOneBatchModel(inputsQid, outputsQid, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    MbufHeadMsg headMsg{0};
    headMsg.ret_code = -1;
    std::vector<int64_t> originShape = {2, 3};
    int32_t inputData[] = {4, 7, 5, 5, 1, 0};
    for (const auto qid : inputsQid) {
        DataEnqueue(qid, originShape, TensorDataType::DT_INT32, headMsg, inputData);
    }
    std::vector<void *> outsMbufPtr(inOutNum, nullptr);
    std::vector<bool> getOut(inOutNum, false);
    constexpr uint32_t maxWaitSecond = 5;
    uint32_t waitSecond = 0;
    int32_t getOutNum = 0;
    while (waitSecond < maxWaitSecond) {
        for (size_t i = 0; i < outputsQid.size(); ++i) {
            if (!getOut[i]) {
                auto drvRet = halQueueDeQueue(0, outputsQid[i], &(outsMbufPtr[i]));
                if (drvRet == DRV_ERROR_NONE) {
                    getOut[i] = true;
                    getOutNum++;
                }
            }
        }
        if (getOutNum == inOutNum) {
            break;
        }
        sleep(1);
        waitSecond++;
    }
    for (size_t i = 0; i < outsMbufPtr.size(); ++i) {
        EXPECT_NE(outsMbufPtr[i], nullptr);
        if (outsMbufPtr[i] != nullptr) {
            Mbuf *outMbuf = (Mbuf *)outsMbufPtr[i];
            MbufStImpl *impl = (MbufStImpl *)outMbuf;
            EXPECT_EQ(impl->headMsg.ret_code, -1);
            halMbufFree(outMbuf);
        }
    }
    executor.Stop();
    executor.WaitForStop();
    dlog_setlevel(0, DLOG_WARN, 1);
}

// batch_size = 3, timeout = 0, slide_stride = 0
TEST_F(CountBatchFlowFuncSTest, basic_test_only_batchSize)
{
    int32_t inOutNum = 2;
    std::vector<uint32_t> inputsQid(inOutNum, 0);
    std::vector<uint32_t> outputsQid(inOutNum, 0);
    std::map<std::string, ff::udf::AttrValue> attrs;
    int64_t size = 3;
    CreateCountBatchAttr(3, 0, false, 0, attrs);
    std::string batchModelPath = CreateOnlyOneBatchModel(inputsQid, outputsQid, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    MbufHeadMsg headMsg{0};
    std::vector<int64_t> shape = {2, 3};
    int32_t inputData[] = {4, 7, 5, 5, 1, 0};
    std::vector<void *> outsMbufPtr(inOutNum, nullptr);
    std::vector<bool> getOut(inOutNum, false);
    constexpr uint32_t maxWaitSecond = 5;
    uint32_t waitSecond = 0;
    int32_t getOutNum = 0;
    for (int64_t loopIndex = 0; loopIndex < size; ++loopIndex) {
        waitSecond = 0;
        getOutNum = 0;
        outsMbufPtr.resize(inOutNum, nullptr);
        getOut.resize(inOutNum, false);
        for (const auto qid : inputsQid) {
            DataEnqueue(qid, shape, TensorDataType::DT_INT32, headMsg, inputData);
        }
        while (waitSecond < maxWaitSecond) {
            for (size_t i = 0; i < outputsQid.size(); ++i) {
                if (!getOut[i]) {
                    auto drvRet = halQueueDeQueue(0, outputsQid[i], &(outsMbufPtr[i]));
                    if (drvRet == DRV_ERROR_NONE) {
                        getOut[i] = true;
                        getOutNum++;
                    }
                }
            }
            if (getOutNum == inOutNum) {
                break;
            }
            sleep(1);
            waitSecond++;
        }
        if (loopIndex < size - 1) {
            for (size_t i = 0; i < outsMbufPtr.size(); ++i) {
                EXPECT_EQ(outsMbufPtr[i], nullptr);
            }
        } else {
            int32_t expectOut[] = {
                4, 7, 5, 5, 1, 0, 4, 7, 5, 5, 1, 0, 4, 7, 5, 5, 1, 0, 4, 7, 5, 5, 1, 0, 4, 7, 5, 5, 1, 0};
            shape = {size, 2, 3};
            for (size_t i = 0; i < outsMbufPtr.size(); ++i) {
                EXPECT_NE(outsMbufPtr[i], nullptr);
                if (outsMbufPtr[i] != nullptr) {
                    Mbuf *outMbuf = (Mbuf *)outsMbufPtr[i];
                    CheckMbufData(outMbuf, shape, TensorDataType::DT_INT32, expectOut, CalcElementCnt(shape));
                    halMbufFree(outMbuf);
                }
            }
        }
    }
    executor.Stop();
    executor.WaitForStop();
}

// batch_size = 3, timeout = 0, slide_stride = 1
TEST_F(CountBatchFlowFuncSTest, basic_test_with_slide_stride)
{
    int32_t inOutNum = 2;
    std::vector<uint32_t> inputsQid(inOutNum, 0);
    std::vector<uint32_t> outputsQid(inOutNum, 0);
    std::map<std::string, ff::udf::AttrValue> attrs;
    int64_t size = 3;
    CreateCountBatchAttr(3, 0, false, 1, attrs);
    std::string batchModelPath = CreateOnlyOneBatchModel(inputsQid, outputsQid, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    MbufHeadMsg headMsg{0};
    std::vector<int64_t> originShape = {2, 3};
    std::vector<int64_t> newShape = {2, 3};
    int32_t inputData[] = {4, 7, 5, 5, 1, 0};
    std::vector<void *> outsMbufPtr(inOutNum, nullptr);
    std::vector<bool> getOut(inOutNum, false);
    constexpr uint32_t maxWaitSecond = 5;
    uint32_t waitSecond = 0;
    int32_t getOutNum = 0;
    for (int64_t loopIndex = 0; loopIndex < size; ++loopIndex) {
        waitSecond = 0;
        getOutNum = 0;
        for (int32_t numIndex = 0; numIndex < inOutNum; ++numIndex) {
            getOut[numIndex] = false;
            outsMbufPtr[numIndex] = nullptr;
        }
        getOut.resize(inOutNum, false);
        for (const auto qid : inputsQid) {
            DataEnqueue(qid, originShape, TensorDataType::DT_INT32, headMsg, inputData);
        }
        while (waitSecond < maxWaitSecond) {
            for (size_t i = 0; i < outputsQid.size(); ++i) {
                if (!getOut[i]) {
                    auto drvRet = halQueueDeQueue(0, outputsQid[i], &(outsMbufPtr[i]));
                    if (drvRet == DRV_ERROR_NONE) {
                        getOut[i] = true;
                        getOutNum++;
                    }
                }
            }
            if (getOutNum == inOutNum) {
                break;
            }
            sleep(1);
            waitSecond++;
        }
        if (loopIndex < size - 1) {
            for (size_t i = 0; i < outsMbufPtr.size(); ++i) {
                EXPECT_EQ(outsMbufPtr[i], nullptr);
            }
        } else {
            int32_t expectOut[] = {4, 7, 5, 5, 1, 0, 4, 7, 5, 5, 1, 0, 4, 7, 5, 5, 1, 0};
            newShape = {size, 2, 3};
            for (size_t i = 0; i < outsMbufPtr.size(); ++i) {
                if (outsMbufPtr[i] != nullptr) {
                    Mbuf *outMbuf = (Mbuf *)outsMbufPtr[i];
                    CheckMbufData(outMbuf, newShape, TensorDataType::DT_INT32, expectOut, CalcElementCnt(newShape));
                    halMbufFree(outMbuf);
                }
            }
        }
    }
    executor.Stop();
    executor.WaitForStop();
}

// batch_size = 0, timeout = 100, padding = true, slide_stride = 0
TEST_F(CountBatchFlowFuncSTest, abnormal_test_with_no_batchSize)
{
    int32_t inOutNum = 2;
    std::vector<uint32_t> inputsQid(inOutNum, 0);
    std::vector<uint32_t> outputsQid(inOutNum, 0);
    std::map<std::string, ff::udf::AttrValue> attrs;
    int64_t stride = 1;
    ff::udf::AttrValue timeoutVal;
    timeoutVal.set_i(100);
    attrs["timeout"] = timeoutVal;
    ff::udf::AttrValue padding;
    padding.set_b(true);
    attrs["padding"] = padding;
    std::string batchModelPath = CreateOnlyOneBatchModel(inputsQid, outputsQid, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    MbufHeadMsg headMsg{0};
    std::vector<int64_t> originShape = {2, 3};
    std::vector<int64_t> newShape = {2, 3};
    int32_t inputData[] = {4, 7, 5, 5, 1, 0};
    std::vector<void *> outsMbufPtr(inOutNum, nullptr);
    std::vector<bool> getOut(inOutNum, false);
    constexpr uint32_t maxWaitSecond = 5;
    uint32_t waitSecond = 0;
    int32_t getOutNum = 0;
    for (const auto qid : inputsQid) {
        DataEnqueue(qid, originShape, TensorDataType::DT_INT32, headMsg, inputData);
        DataEnqueue(qid, originShape, TensorDataType::DT_INT32, headMsg, inputData);
    }
    while (waitSecond < maxWaitSecond) {
        for (size_t i = 0; i < outputsQid.size(); ++i) {
            if (!getOut[i]) {
                auto drvRet = halQueueDeQueue(0, outputsQid[i], &(outsMbufPtr[i]));
                if (drvRet == DRV_ERROR_NONE) {
                    getOut[i] = true;
                    getOutNum++;
                }
            }
        }
        if (getOutNum == inOutNum) {
            break;
        }
        sleep(1);
        waitSecond++;
    }
    int32_t expectOut[] = {4, 7, 5, 5, 1, 0, 4, 7, 5, 5, 1, 0, 0, 0, 0, 0, 0, 0};
    for (size_t i = 0; i < outsMbufPtr.size(); ++i) {
        EXPECT_EQ(outsMbufPtr[i], nullptr);
    }
    executor.Stop();
    executor.WaitForStop();
}

// batch_size = 3, timeout = 100, padding = false, slide_stride = 0
TEST_F(CountBatchFlowFuncSTest, timeout_test_with_no_padding)
{
    int32_t inOutNum = 2;
    std::vector<uint32_t> inputsQid(inOutNum, 0);
    std::vector<uint32_t> outputsQid(inOutNum, 0);
    std::map<std::string, ff::udf::AttrValue> attrs;
    int64_t size = 3;
    CreateCountBatchAttr(3, 100, false, 0, attrs);
    std::string batchModelPath = CreateOnlyOneBatchModel(inputsQid, outputsQid, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    MbufHeadMsg headMsg{0};
    std::vector<int64_t> originShape = {2, 3};
    std::vector<int64_t> newShape = {2, 3};
    int32_t inputData[] = {4, 7, 5, 5, 1, 0};
    std::vector<void *> outsMbufPtr(inOutNum, nullptr);
    std::vector<bool> getOut(inOutNum, false);
    constexpr uint32_t maxWaitSecond = 5;
    uint32_t waitSecond = 0;
    int32_t getOutNum = 0;
    for (const auto qid : inputsQid) {
        DataEnqueue(qid, originShape, TensorDataType::DT_INT32, headMsg, inputData);
        DataEnqueue(qid, originShape, TensorDataType::DT_INT32, headMsg, inputData);
    }
    while (waitSecond < maxWaitSecond) {
        for (size_t i = 0; i < outputsQid.size(); ++i) {
            if (!getOut[i]) {
                auto drvRet = halQueueDeQueue(0, outputsQid[i], &(outsMbufPtr[i]));
                if (drvRet == DRV_ERROR_NONE) {
                    getOut[i] = true;
                    getOutNum++;
                }
            }
        }
        if (getOutNum == inOutNum) {
            break;
        }
        sleep(1);
        waitSecond++;
    }
    int32_t expectOut[] = {4, 7, 5, 5, 1, 0, 4, 7, 5, 5, 1, 0};
    newShape = {2, 2, 3};
    for (size_t i = 0; i < outsMbufPtr.size(); ++i) {
        EXPECT_NE(outsMbufPtr[i], nullptr);
        if (outsMbufPtr[i] != nullptr) {
            Mbuf *outMbuf = (Mbuf *)outsMbufPtr[i];
            CheckMbufData(outMbuf, newShape, TensorDataType::DT_INT32, expectOut, CalcElementCnt(newShape));
            halMbufFree(outMbuf);
        }
    }
    executor.Stop();
    executor.WaitForStop();
}

TEST_F(CountBatchFlowFuncSTest, input_data_type_error)
{
    int32_t inOutNum = 2;
    std::vector<uint32_t> inputsQid(inOutNum, 0);
    std::vector<uint32_t> outputsQid(inOutNum, 0);
    std::map<std::string, ff::udf::AttrValue> attrs;
    int64_t size = 3;
    CreateCountBatchAttr(3, 100, true, 0, attrs);
    std::string batchModelPath = CreateOnlyOneBatchModel(inputsQid, outputsQid, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    MbufHeadMsg headMsg{0};
    std::vector<int64_t> originShape = {2, 3};
    std::vector<int64_t> newShape = {2, 3};
    int32_t inputData1[] = {4, 7, 5, 5, 1, 0};
    int64_t inputData2[] = {4, 7, 5, 5, 1, 0};
    std::vector<void *> outsMbufPtr(inOutNum, nullptr);
    std::vector<bool> getOut(inOutNum, false);
    constexpr uint32_t maxWaitSecond = 5;
    uint32_t waitSecond = 0;
    int32_t getOutNum = 0;
    for (const auto qid : inputsQid) {
        DataEnqueue(qid, originShape, TensorDataType::DT_INT32, headMsg, inputData1);
        DataEnqueue(qid, originShape, TensorDataType::DT_INT64, headMsg, inputData2);
    }
    while (waitSecond < maxWaitSecond) {
        for (size_t i = 0; i < outputsQid.size(); ++i) {
            if (!getOut[i]) {
                auto drvRet = halQueueDeQueue(0, outputsQid[i], &(outsMbufPtr[i]));
                if (drvRet == DRV_ERROR_NONE) {
                    getOut[i] = true;
                    getOutNum++;
                }
            }
        }
        if (getOutNum == inOutNum) {
            break;
        }
        sleep(1);
        waitSecond++;
    }
    for (size_t i = 0; i < outsMbufPtr.size(); ++i) {
        EXPECT_NE(outsMbufPtr[i], nullptr);
        if (outsMbufPtr[i] != nullptr) {
            Mbuf *outMbuf = (Mbuf *)outsMbufPtr[i];
            halMbufFree(outMbuf);
        }
    }

    executor.Stop();
    executor.WaitForStop();
}

TEST_F(CountBatchFlowFuncSTest, input_shape_error)
{
    int32_t inOutNum = 2;
    std::vector<uint32_t> inputsQid(inOutNum, 0);
    std::vector<uint32_t> outputsQid(inOutNum, 0);
    std::map<std::string, ff::udf::AttrValue> attrs;
    int64_t size = 3;
    CreateCountBatchAttr(3, 100, true, 0, attrs);
    std::string batchModelPath = CreateOnlyOneBatchModel(inputsQid, outputsQid, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    MbufHeadMsg headMsg{0};
    int32_t inputData1[] = {4, 7, 5, 5, 1, 0};
    int32_t inputData2[] = {4, 7, 5, 5};
    std::vector<void *> outsMbufPtr(inOutNum, nullptr);
    std::vector<bool> getOut(inOutNum, false);
    constexpr uint32_t maxWaitSecond = 5;
    uint32_t waitSecond = 0;
    int32_t getOutNum = 0;
    for (const auto qid : inputsQid) {
        DataEnqueue(qid, {2, 3}, TensorDataType::DT_INT32, headMsg, inputData1);
        DataEnqueue(qid, {2, 2}, TensorDataType::DT_INT32, headMsg, inputData2);
    }
    while (waitSecond < maxWaitSecond) {
        for (size_t i = 0; i < outputsQid.size(); ++i) {
            if (!getOut[i]) {
                auto drvRet = halQueueDeQueue(0, outputsQid[i], &(outsMbufPtr[i]));
                if (drvRet == DRV_ERROR_NONE) {
                    getOut[i] = true;
                    getOutNum++;
                }
            }
        }
        if (getOutNum == inOutNum) {
            break;
        }
        sleep(1);
        waitSecond++;
    }
    for (size_t i = 0; i < outsMbufPtr.size(); ++i) {
        EXPECT_NE(outsMbufPtr[i], nullptr);
        if (outsMbufPtr[i] != nullptr) {
            Mbuf *outMbuf = (Mbuf *)outsMbufPtr[i];
            halMbufFree(outMbuf);
        }
    }

    executor.Stop();
    executor.WaitForStop();
}

// batch_size = 3, timeout = 100, padding = true, slide_stride = 0
TEST_F(CountBatchFlowFuncSTest, timeout_test_with_padding)
{
    int32_t inOutNum = 2;
    std::vector<uint32_t> inputsQid(inOutNum, 0);
    std::vector<uint32_t> outputsQid(inOutNum, 0);
    std::map<std::string, ff::udf::AttrValue> attrs;
    int64_t size = 3;
    CreateCountBatchAttr(3, 100, true, 0, attrs);
    std::string batchModelPath = CreateOnlyOneBatchModel(inputsQid, outputsQid, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    MbufHeadMsg headMsg{0};
    std::vector<int64_t> originShape = {2, 3};
    std::vector<int64_t> newShape = {2, 3};
    int32_t inputData[] = {4, 7, 5, 5, 1, 0};
    std::vector<void *> outsMbufPtr(inOutNum, nullptr);
    std::vector<bool> getOut(inOutNum, false);
    constexpr uint32_t maxWaitSecond = 5;
    uint32_t waitSecond = 0;
    int32_t getOutNum = 0;
    for (const auto qid : inputsQid) {
        DataEnqueue(qid, originShape, TensorDataType::DT_INT32, headMsg, inputData);
        DataEnqueue(qid, originShape, TensorDataType::DT_INT32, headMsg, inputData);
    }
    while (waitSecond < maxWaitSecond) {
        for (size_t i = 0; i < outputsQid.size(); ++i) {
            if (!getOut[i]) {
                auto drvRet = halQueueDeQueue(0, outputsQid[i], &(outsMbufPtr[i]));
                if (drvRet == DRV_ERROR_NONE) {
                    getOut[i] = true;
                    getOutNum++;
                }
            }
        }
        if (getOutNum == inOutNum) {
            break;
        }
        sleep(1);
        waitSecond++;
    }
    int32_t expectOut[] = {4, 7, 5, 5, 1, 0, 4, 7, 5, 5, 1, 0, 0, 0, 0, 0, 0, 0};
    newShape = {size, 2, 3};
    for (size_t i = 0; i < outsMbufPtr.size(); ++i) {
        EXPECT_NE(outsMbufPtr[i], nullptr);
        if (outsMbufPtr[i] != nullptr) {
            Mbuf *outMbuf = (Mbuf *)outsMbufPtr[i];
            CheckMbufData(outMbuf, newShape, TensorDataType::DT_INT32, expectOut, CalcElementCnt(newShape));
            halMbufFree(outMbuf);
        }
    }
    executor.Stop();
    executor.WaitForStop();
}

// batch_size = 3, timeout = 100, padding = true, slide_stride = 3
TEST_F(CountBatchFlowFuncSTest, basic_test_all)
{
    int32_t inOutNum = 2;
    std::vector<uint32_t> inputsQid(inOutNum, 0);
    std::vector<uint32_t> outputsQid(inOutNum, 0);
    std::map<std::string, ff::udf::AttrValue> attrs;
    int64_t size = 5;
    CreateCountBatchAttr(5, 300, true, 2, attrs);
    std::string batchModelPath = CreateOnlyOneBatchModel(inputsQid, outputsQid, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    MbufHeadMsg headMsg{0};
    std::vector<int64_t> originShape = {2, 2};
    std::vector<int64_t> newShape = {2, 2};
    int32_t inputData[] = {4, 7, 5, 5};
    std::vector<void *> outsMbufPtr(inOutNum, nullptr);
    std::vector<bool> getOut(inOutNum, false);
    constexpr uint32_t maxWaitSecond = 5;
    uint32_t waitSecond = 0;
    int32_t getOutNum = 0;
    for (const auto qid : inputsQid) {
        DataEnqueue(qid, originShape, TensorDataType::DT_INT32, headMsg, inputData);
        DataEnqueue(qid, originShape, TensorDataType::DT_INT32, headMsg, inputData);
        DataEnqueue(qid, originShape, TensorDataType::DT_INT32, headMsg, inputData);
        DataEnqueue(qid, originShape, TensorDataType::DT_INT32, headMsg, inputData);
        DataEnqueue(qid, originShape, TensorDataType::DT_INT32, headMsg, inputData);
        DataEnqueue(qid, originShape, TensorDataType::DT_INT32, headMsg, inputData);
        DataEnqueue(qid, originShape, TensorDataType::DT_INT32, headMsg, inputData);
    }
    while (waitSecond < maxWaitSecond) {
        for (size_t i = 0; i < outputsQid.size(); ++i) {
            if (!getOut[i]) {
                auto drvRet = halQueueDeQueue(0, outputsQid[i], &(outsMbufPtr[i]));
                if (drvRet == DRV_ERROR_NONE) {
                    getOut[i] = true;
                    getOutNum++;
                }
            }
        }
        if (getOutNum == inOutNum) {
            break;
        }
        sleep(1);
        waitSecond++;
    }
    int32_t expectOut[] = {4, 7, 5, 5, 4, 7, 5, 5, 4, 7, 5, 5, 4, 7, 5, 5, 4, 7, 5, 5};
    newShape = {size, 2, 2};
    for (size_t i = 0; i < outsMbufPtr.size(); ++i) {
        EXPECT_NE(outsMbufPtr[i], nullptr);
        if (outsMbufPtr[i] != nullptr) {
            Mbuf *outMbuf = (Mbuf *)outsMbufPtr[i];
            CheckMbufData(outMbuf, newShape, TensorDataType::DT_INT32, expectOut, CalcElementCnt(newShape));
            halMbufFree(outMbuf);
        }
    }
    waitSecond = 0;
    for (int32_t index = 0; index < inOutNum; ++index) {
        getOut[index] = false;
        outsMbufPtr[index] = nullptr;
    }
    while (waitSecond < maxWaitSecond) {
        for (size_t i = 0; i < outputsQid.size(); ++i) {
            if (!getOut[i]) {
                auto drvRet = halQueueDeQueue(0, outputsQid[i], &(outsMbufPtr[i]));
                if (drvRet == DRV_ERROR_NONE) {
                    getOut[i] = true;
                    getOutNum++;
                }
            }
        }
        if (getOutNum == inOutNum) {
            break;
        }
        sleep(1);
        waitSecond++;
    }
    int expectOut2[] = {4, 7, 5, 5, 4, 7, 5, 5, 4, 7, 5, 5, 4, 7, 5, 5, 4, 7, 5, 5};
    newShape = {size, 2, 2};
    for (size_t i = 0; i < outsMbufPtr.size(); ++i) {
        EXPECT_NE(outsMbufPtr[i], nullptr);
        if (outsMbufPtr[i] != nullptr) {
            Mbuf *outMbuf = (Mbuf *)outsMbufPtr[i];
            CheckMbufData(outMbuf, newShape, TensorDataType::DT_INT32, expectOut2, CalcElementCnt(newShape));
            halMbufFree(outMbuf);
        }
    }

    waitSecond = 0;
    for (int32_t index = 0; index < inOutNum; ++index) {
        getOut[index] = false;
        outsMbufPtr[index] = nullptr;
    }
    while (waitSecond < maxWaitSecond) {
        for (size_t i = 0; i < outputsQid.size(); ++i) {
            if (!getOut[i]) {
                auto drvRet = halQueueDeQueue(0, outputsQid[i], &(outsMbufPtr[i]));
                if (drvRet == DRV_ERROR_NONE) {
                    getOut[i] = true;
                    getOutNum++;
                }
            }
        }
        if (getOutNum == inOutNum) {
            break;
        }
        sleep(1);
        waitSecond++;
    }
    int32_t expectOut3[] = {4, 7, 5, 5, 4, 7, 5, 5, 4, 7, 5, 5, 0, 0, 0, 0, 0, 0, 0, 0};
    newShape = {5, 2, 2};
    for (size_t i = 0; i < outsMbufPtr.size(); ++i) {
        EXPECT_NE(outsMbufPtr[i], nullptr);
        if (outsMbufPtr[i] != nullptr) {
            Mbuf *outMbuf = (Mbuf *)outsMbufPtr[i];
            CheckMbufData(outMbuf, newShape, TensorDataType::DT_INT32, expectOut3, CalcElementCnt(newShape));
            halMbufFree(outMbuf);
        }
    }
    // forth
    waitSecond = 0;
    for (int32_t index = 0; index < inOutNum; ++index) {
        getOut[index] = false;
        outsMbufPtr[index] = nullptr;
    }
    while (waitSecond < maxWaitSecond) {
        for (size_t i = 0; i < outputsQid.size(); ++i) {
            if (!getOut[i]) {
                auto drvRet = halQueueDeQueue(0, outputsQid[i], &(outsMbufPtr[i]));
                if (drvRet == DRV_ERROR_NONE) {
                    getOut[i] = true;
                    getOutNum++;
                }
            }
        }
        if (getOutNum == inOutNum) {
            break;
        }
        sleep(1);
        waitSecond++;
    }
    int32_t expectOut4[] = {4, 7, 5, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    newShape = {5, 2, 2};
    for (size_t i = 0; i < outsMbufPtr.size(); ++i) {
        EXPECT_NE(outsMbufPtr[i], nullptr);
        if (outsMbufPtr[i] != nullptr) {
            Mbuf *outMbuf = (Mbuf *)outsMbufPtr[i];
            CheckMbufData(outMbuf, newShape, TensorDataType::DT_INT32, expectOut4, CalcElementCnt(newShape));
            halMbufFree(outMbuf);
        }
    }
    executor.Stop();
    executor.WaitForStop();
}

TEST_F(CountBatchFlowFuncSTest, memset_failed)
{
    int32_t inOutNum = 2;
    std::vector<uint32_t> inputsQid(inOutNum, 0);
    std::vector<uint32_t> outputsQid(inOutNum, 0);
    std::map<std::string, ff::udf::AttrValue> attrs;
    int64_t size = 3;
    CreateCountBatchAttr(3, 100, true, 0, attrs);
    std::string batchModelPath = CreateOnlyOneBatchModel(inputsQid, outputsQid, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    MbufHeadMsg headMsg{0};
    int32_t inputData[] = {4, 7, 5, 5, 1, 0};
    std::vector<void *> outsMbufPtr(inOutNum, nullptr);
    std::vector<bool> getOut(inOutNum, false);
    constexpr uint32_t maxWaitSecond = 5;
    uint32_t waitSecond = 0;
    int32_t getOutNum = 0;
    MOCKER(memcpy_s).stubs().will(returnValue((int)-1));
    for (const auto qid : inputsQid) {
        DataEnqueue(qid, {2, 3}, TensorDataType::DT_INT32, headMsg, inputData);
        DataEnqueue(qid, {2, 3}, TensorDataType::DT_INT32, headMsg, inputData);
    }
    while (waitSecond < maxWaitSecond) {
        for (size_t i = 0; i < outputsQid.size(); ++i) {
            if (!getOut[i]) {
                auto drvRet = halQueueDeQueue(0, outputsQid[i], &(outsMbufPtr[i]));
                if (drvRet == DRV_ERROR_NONE) {
                    getOut[i] = true;
                    getOutNum++;
                }
            }
        }
        if (getOutNum == inOutNum) {
            break;
        }
        sleep(1);
        waitSecond++;
    }
    for (size_t i = 0; i < outsMbufPtr.size(); ++i) {
        EXPECT_EQ(outsMbufPtr[i], nullptr);
    }

    executor.Stop();
    executor.WaitForStop();
    executor.Destroy();
}
}  // namespace FlowFunc
