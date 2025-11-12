/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include <list>
#include <condition_variable>
#include "gtest/gtest.h"
#include "utils/udf_utils.h"
#include "stub/udf_stub.h"
#include "common/data_utils.h"
#include "execute/flow_func_executor.h"
#include "model/flow_func_model.h"
#include "config/global_config.h"

namespace FlowFunc {
class TimeBatchFlowFuncSTest : public testing::Test {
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
        for (auto qid:recordQueueIds) {
            DestroyQueue(qid);
        }
        DestroyQueue(reqQueueId);
        DestroyQueue(rspQueueId);
        recordQueueIds.clear();
        GlobalConfig::Instance().SetMessageQueueIds(UINT32_MAX, UINT32_MAX);
        ClearStubEschedEvents();
    }

    std::string CreateOnlyOneBatchModel(std::vector<uint32_t> &inputsQid, std::vector<uint32_t> &outputsQid,
        const std::map<std::string, ff::udf::AttrValue> &attrs)
    {
        ff::udf::UdfModelDef modelDef;
        CreateUdfModel(modelDef, "_BuiltIn_TimeBatch", __FILE__, {});
        auto udfDef = modelDef.mutable_udf_def(0);

        auto protoAttrs = udfDef->mutable_attrs();
        for (const auto &attr : attrs) {
            protoAttrs->insert({attr.first, attr.second});
        }
        auto protoPath = WriteProto(modelDef, "TimeBatchFlowFuncSt.pb");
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

protected:
    std::vector<uint32_t> recordQueueIds;
    uint32_t reqQueueId;
    uint32_t rspQueueId;
};

// window = -1, batch_dim = -1, drop_remainder = false;
TEST_F(TimeBatchFlowFuncSTest, timebatch_with_flag_and_default_attr_value)
{
    int32_t inOutNum = 2;
    std::vector<uint32_t> inputsQid(inOutNum, 0);
    std::vector<uint32_t> outputsQid(inOutNum, 0);
    std::map<std::string, ff::udf::AttrValue> attrs;
    ff::udf::AttrValue window;
    window.set_i(-1);
    attrs["window"] = window;
    ff::udf::AttrValue batchDim;
    batchDim.set_i(-1);
    attrs["batch_dim"] = batchDim;
    ff::udf::AttrValue dropRemainder;
    dropRemainder.set_b(false);
    attrs["drop_remainder"] = dropRemainder;
    std::string batchModelPath = CreateOnlyOneBatchModel(inputsQid, outputsQid, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    MbufHeadMsg headMsg{0};
    std::vector<int64_t> shape = {2, 3, 4};
    int32_t inputData[] = { 4, 7, 5, 5, 1, 0, 9, 6, 7, 8, 6, 0, 6, 4, 6, 3, 7, 5, 5, 8, 5, 6, 7, 3 };
    for (const auto qid : inputsQid) {
        DataEnqueue(qid, shape, TensorDataType::DT_INT32, headMsg, inputData);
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
        EXPECT_EQ(outsMbufPtr[i], nullptr);
    }

    headMsg.flags = 1;
    for (const auto qid : inputsQid) {
        DataEnqueue(qid, shape, TensorDataType::DT_INT32, headMsg, inputData);
    }
    waitSecond = 0;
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
    int32_t expectOut[] = {4, 7, 5, 5, 1, 0, 9, 6, 7, 8, 6, 0, 6, 4, 6, 3, 7, 5, 5, 8, 5, 6, 7, 3, 4, 7, 5, 5, 1, 0, 9,
        6, 7, 8, 6, 0, 6, 4, 6, 3, 7, 5, 5, 8, 5, 6, 7, 3};
    shape.insert(shape.begin(), inOutNum);
    for (size_t i = 0; i < outsMbufPtr.size(); ++i) {
        EXPECT_NE(outsMbufPtr[i], nullptr);
        if (outsMbufPtr[i] != nullptr) {
            Mbuf *outMbuf = (Mbuf *)outsMbufPtr[i];
            CheckMbufData(outMbuf, shape, TensorDataType::DT_INT32, expectOut, CalcElementCnt(shape));
            halMbufFree(outMbuf);
        }
    }
    executor.Stop();
    executor.WaitForStop();
}

// window = -1, batch_dim = 0, drop_remainder = false;
TEST_F(TimeBatchFlowFuncSTest, timebatch_with_flag_and_batch_dim_0_drop_remainder_false)
{
    int32_t inOutNum = 2;
    std::vector<uint32_t> inputsQid(inOutNum, 0);
    std::vector<uint32_t> outputsQid(inOutNum, 0);
    std::map<std::string, ff::udf::AttrValue> attrs;
    ff::udf::AttrValue window;
    window.set_i(-1);
    attrs["window"] = window;
    ff::udf::AttrValue batchDim;
    batchDim.set_i(0);
    attrs["batch_dim"] = batchDim;
    ff::udf::AttrValue dropRemainder;
    dropRemainder.set_b(false);
    attrs["drop_remainder"] = dropRemainder;
    std::string batchModelPath = CreateOnlyOneBatchModel(inputsQid, outputsQid, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    MbufHeadMsg headMsg{0};
    std::vector<int64_t> shape = {2, 3, 4};
    int32_t inputData[] = { 4, 7, 5, 5, 1, 0, 9, 6, 7, 8, 6, 0, 6, 4, 6, 3, 7, 5, 5, 8, 5, 6, 7, 3 };
    for (const auto qid : inputsQid) {
        DataEnqueue(qid, shape, TensorDataType::DT_INT32, headMsg, inputData);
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
        EXPECT_EQ(outsMbufPtr[i], nullptr);
    }

    headMsg.flags = 1;
    for (const auto qid : inputsQid) {
        DataEnqueue(qid, shape, TensorDataType::DT_INT32, headMsg, inputData);
    }
    waitSecond = 0;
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
    int32_t expectOut[] = {4, 7, 5, 5, 1, 0, 9, 6, 7, 8, 6, 0, 6, 4, 6, 3, 7, 5, 5, 8, 5, 6, 7, 3, 4, 7, 5, 5, 1, 0, 9,
        6, 7, 8, 6, 0, 6, 4, 6, 3, 7, 5, 5, 8, 5, 6, 7, 3};
    shape[batchDim.i()] = shape[batchDim.i()] * 2;
    for (size_t i = 0; i < outsMbufPtr.size(); ++i) {
        EXPECT_NE(outsMbufPtr[i], nullptr);
        if (outsMbufPtr[i] != nullptr) {
            Mbuf *outMbuf = (Mbuf *)outsMbufPtr[i];
            CheckMbufData(outMbuf, shape, TensorDataType::DT_INT32, expectOut, CalcElementCnt(shape));
            halMbufFree(outMbuf);
        }
    }
    executor.Stop();
    executor.WaitForStop();
}

// window = -1, batch_dim = 1, drop_remainder = false;
TEST_F(TimeBatchFlowFuncSTest, timebatch_with_flag_and_batch_dim_1_drop_remainder_false)
{
    int32_t inOutNum = 2;
    std::vector<uint32_t> inputsQid(inOutNum, 0);
    std::vector<uint32_t> outputsQid(inOutNum, 0);
    std::map<std::string, ff::udf::AttrValue> attrs;
    ff::udf::AttrValue window;
    window.set_i(-1);
    attrs["window"] = window;
    ff::udf::AttrValue batchDim;
    batchDim.set_i(1);
    attrs["batch_dim"] = batchDim;
    ff::udf::AttrValue dropRemainder;
    dropRemainder.set_b(false);
    attrs["drop_remainder"] = dropRemainder;
    std::string batchModelPath = CreateOnlyOneBatchModel(inputsQid, outputsQid, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    MbufHeadMsg headMsg{0};
    std::vector<int64_t> shape = {2, 3, 4};
    int32_t inputData[] = { 4, 7, 5, 5, 1, 0, 9, 6, 7, 8, 6, 0, 6, 4, 6, 3, 7, 5, 5, 8, 5, 6, 7, 3 };
    for (const auto qid : inputsQid) {
        DataEnqueue(qid, shape, TensorDataType::DT_INT32, headMsg, inputData);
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
        EXPECT_EQ(outsMbufPtr[i], nullptr);
    }

    headMsg.flags = 1;
    for (const auto qid : inputsQid) {
        DataEnqueue(qid, shape, TensorDataType::DT_INT32, headMsg, inputData);
    }
    waitSecond = 0;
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
    int32_t expectOut[] = {4, 7, 5, 5, 1, 0, 9, 6, 7, 8, 6, 0, 4, 7, 5, 5, 1, 0, 9, 6, 7, 8, 6, 0, 6, 4, 6, 3, 7, 5, 5,
        8, 5, 6, 7, 3, 6, 4, 6, 3, 7, 5, 5, 8, 5, 6, 7, 3};
    shape[batchDim.i()] = shape[batchDim.i()] * 2;
    for (size_t i = 0; i < outsMbufPtr.size(); ++i) {
        EXPECT_NE(outsMbufPtr[i], nullptr);
        if (outsMbufPtr[i] != nullptr) {
            Mbuf *outMbuf = (Mbuf *)outsMbufPtr[i];
            CheckMbufData(outMbuf, shape, TensorDataType::DT_INT32, expectOut, CalcElementCnt(shape));
            halMbufFree(outMbuf);
        }
    }
    executor.Stop();
    executor.WaitForStop();
}

// window = -1, batch_dim = 2, drop_remainder = false;
TEST_F(TimeBatchFlowFuncSTest, timebatch_with_flag_and_batch_dim_2_drop_remainder_false)
{
    int32_t inOutNum = 2;
    std::vector<uint32_t> inputsQid(inOutNum, 0);
    std::vector<uint32_t> outputsQid(inOutNum, 0);
    std::map<std::string, ff::udf::AttrValue> attrs;
    ff::udf::AttrValue window;
    window.set_i(-1);
    attrs["window"] = window;
    ff::udf::AttrValue batchDim;
    batchDim.set_i(2);
    attrs["batch_dim"] = batchDim;
    ff::udf::AttrValue dropRemainder;
    dropRemainder.set_b(false);
    attrs["drop_remainder"] = dropRemainder;
    std::string batchModelPath = CreateOnlyOneBatchModel(inputsQid, outputsQid, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    MbufHeadMsg headMsg{0};
    std::vector<int64_t> shape = {2, 3, 4};
    int32_t inputData[] = { 4, 7, 5, 5, 1, 0, 9, 6, 7, 8, 6, 0, 6, 4, 6, 3, 7, 5, 5, 8, 5, 6, 7, 3 };
    for (const auto qid : inputsQid) {
        DataEnqueue(qid, shape, TensorDataType::DT_INT32, headMsg, inputData);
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
        EXPECT_EQ(outsMbufPtr[i], nullptr);
    }

    headMsg.flags = 1;
    for (const auto qid : inputsQid) {
        DataEnqueue(qid, shape, TensorDataType::DT_INT32, headMsg, inputData);
    }
    waitSecond = 0;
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
    int32_t expectOut[] = {4, 7, 5, 5, 4, 7, 5, 5, 1, 0, 9, 6, 1, 0, 9, 6, 7, 8, 6, 0, 7, 8, 6, 0, 6, 4, 6, 3, 6, 4, 6,
        3, 7, 5, 5, 8, 7, 5, 5, 8, 5, 6, 7, 3, 5, 6, 7, 3};
    shape[batchDim.i()] = shape[batchDim.i()] * 2;
    for (size_t i = 0; i < outsMbufPtr.size(); ++i) {
        EXPECT_NE(outsMbufPtr[i], nullptr);
        if (outsMbufPtr[i] != nullptr) {
            Mbuf *outMbuf = (Mbuf *)outsMbufPtr[i];
            CheckMbufData(outMbuf, shape, TensorDataType::DT_INT32, expectOut, CalcElementCnt(shape));
            halMbufFree(outMbuf);
        }
    }
    executor.Stop();
    executor.WaitForStop();
}

// window = -1, batch_dim = 2, drop_remainder = false;
TEST_F(TimeBatchFlowFuncSTest, timebatch_with_flag_and_batch_dim_3_drop_remainder_false)
{
    int32_t inOutNum = 2;
    std::vector<uint32_t> inputsQid(inOutNum, 0);
    std::vector<uint32_t> outputsQid(inOutNum, 0);
    std::map<std::string, ff::udf::AttrValue> attrs;
    ff::udf::AttrValue window;
    window.set_i(-1);
    attrs["window"] = window;
    ff::udf::AttrValue batchDim;
    batchDim.set_i(2);
    attrs["batch_dim"] = batchDim;
    ff::udf::AttrValue dropRemainder;
    dropRemainder.set_b(false);
    attrs["drop_remainder"] = dropRemainder;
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
    std::vector<int64_t> shape = {2, 3, 4};
    int32_t inputData[] = { 4, 7, 5, 5, 1, 0, 9, 6, 7, 8, 6, 0, 6, 4, 6, 3, 7, 5, 5, 8, 5, 6, 7, 3 };
    for (const auto qid : inputsQid) {
        DataEnqueue(qid, shape, TensorDataType::DT_INT32, headMsg, inputData);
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
}

// window = -1, batch_dim = -1, drop_remainder = true;
TEST_F(TimeBatchFlowFuncSTest, timebatch_all_empty_eos_msg)
{
    int32_t inOutNum = 2;
    std::vector<uint32_t> inputsQid(inOutNum, 0);
    std::vector<uint32_t> outputsQid(inOutNum, 0);
    std::map<std::string, ff::udf::AttrValue> attrs;
    ff::udf::AttrValue window;
    window.set_i(-1);
    attrs["window"] = window;
    ff::udf::AttrValue batchDim;
    batchDim.set_i(-1);
    attrs["batch_dim"] = batchDim;
    ff::udf::AttrValue dropRemainder;
    dropRemainder.set_b(true);
    attrs["drop_remainder"] = dropRemainder;
    std::string batchModelPath = CreateOnlyOneBatchModel(inputsQid, outputsQid, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    MbufHeadMsg headMsg{0};
    headMsg.flags = static_cast<uint32_t>(FlowFlag::FLOW_FLAG_EOS);
    headMsg.data_flag = 1U;
    std::vector<int64_t> shape = {0};
    int32_t inputData[0];
    for (const auto qid : inputsQid) {
        DataEnqueue(qid, shape, TensorDataType::DT_INT32, headMsg, inputData);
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
            EXPECT_EQ(impl->headMsg.flags, 1U);
            EXPECT_EQ(impl->headMsg.data_flag, 1U);
            halMbufFree(outMbuf);
        }
    }
    executor.Stop();
    executor.WaitForStop();
}

// window = 5, batch_dim = 2, drop_remainder = true;
TEST_F(TimeBatchFlowFuncSTest, timebatch_publish_empty_eos_msg)
{
    int32_t inOutNum = 2;
    std::vector<uint32_t> inputsQid(inOutNum, 0);
    std::vector<uint32_t> outputsQid(inOutNum, 0);
    std::map<std::string, ff::udf::AttrValue> attrs;
    ff::udf::AttrValue window;
    window.set_i(5);
    attrs["window"] = window;
    ff::udf::AttrValue batchDim;
    batchDim.set_i(2);
    attrs["batch_dim"] = batchDim;
    ff::udf::AttrValue dropRemainder;
    dropRemainder.set_b(true);
    attrs["drop_remainder"] = dropRemainder;
    std::string batchModelPath = CreateOnlyOneBatchModel(inputsQid, outputsQid, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    MbufHeadMsg headMsg{0};
    std::vector<int64_t> shape = {2, 3, 4};
    int32_t inputData[] = { 4, 7, 5, 5, 1, 0, 9, 6, 7, 8, 6, 0, 6, 4, 6, 3, 7, 5, 5, 8, 5, 6, 7, 3 };
    std::vector<void *> outsMbufPtr(inOutNum, nullptr);
    std::vector<bool> getOut(inOutNum, false);
    constexpr uint32_t maxWaitSecond = 5;
    uint32_t waitSecond = 0;
    int32_t getOutNum = 0;
    headMsg.flags = 1;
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
    for (size_t i = 0; i < outsMbufPtr.size(); ++i) {
        EXPECT_NE(outsMbufPtr[i], nullptr);
        if (outsMbufPtr[i] != nullptr) {
            Mbuf *outMbuf = (Mbuf *)outsMbufPtr[i];
            MbufStImpl *impl = (MbufStImpl *)outMbuf;
            EXPECT_EQ(impl->headMsg.flags, 1U);
            EXPECT_EQ(impl->headMsg.data_flag, 1U);
            halMbufFree(outMbuf);
        }
    }
    executor.Stop();
    executor.WaitForStop();
}

// window = 5, batch_dim = 2, drop_remainder = false;
TEST_F(TimeBatchFlowFuncSTest, timebatch_publish_cache_msg)
{
    int32_t inOutNum = 2;
    std::vector<uint32_t> inputsQid(inOutNum, 0);
    std::vector<uint32_t> outputsQid(inOutNum, 0);
    std::map<std::string, ff::udf::AttrValue> attrs;
    ff::udf::AttrValue window;
    window.set_i(5);
    attrs["window"] = window;
    ff::udf::AttrValue batchDim;
    batchDim.set_i(2);
    attrs["batch_dim"] = batchDim;
    ff::udf::AttrValue dropRemainder;
    dropRemainder.set_b(false);
    attrs["drop_remainder"] = dropRemainder;
    std::string batchModelPath = CreateOnlyOneBatchModel(inputsQid, outputsQid, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    MbufHeadMsg headMsg{0};
    std::vector<int64_t> shape = {2, 3, 4};
    int32_t inputData[] = { 4, 7, 5, 5, 1, 0, 9, 6, 7, 8, 6, 0, 6, 4, 6, 3, 7, 5, 5, 8, 5, 6, 7, 3 };
    std::vector<void *> outsMbufPtr(inOutNum, nullptr);
    std::vector<bool> getOut(inOutNum, false);
    constexpr uint32_t maxWaitSecond = 5;
    uint32_t waitSecond = 0;
    int32_t getOutNum = 0;
    for (const auto qid : inputsQid) {
        DataEnqueue(qid, shape, TensorDataType::DT_INT32, headMsg, inputData);
    }
    headMsg.flags = 1;
    headMsg.data_flag |= 1U;
    for (const auto qid : inputsQid) {
        DataEnqueue(qid, {0}, TensorDataType::DT_INT32, headMsg, inputData);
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
            MbufStImpl *impl = (MbufStImpl *)outMbuf;
            EXPECT_EQ(impl->headMsg.flags, 1U);
            EXPECT_EQ(impl->headMsg.data_flag, 0U);
            halMbufFree(outMbuf);
        }
    }
    executor.Stop();
    executor.WaitForStop();
}
}