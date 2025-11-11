/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include <list>
#include <condition_variable>
#include "gtest/gtest.h"
#include "securec.h"
#include "utils/udf_utils.h"
#include "stub/udf_stub.h"
#include "common/data_utils.h"
#include "execute/flow_func_executor.h"
#include "model/flow_func_model.h"
#include "config/global_config.h"

namespace FlowFunc {
class MultiInOutSTest : public testing::Test {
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
        recordQueueIds.clear();
        DestroyQueue(reqQueueId);
        DestroyQueue(rspQueueId);
        GlobalConfig::Instance().SetMessageQueueIds(UINT32_MAX, UINT32_MAX);
    }

    std::string CreateModel(std::vector<uint32_t> &inputQueues, std::vector<uint32_t> &outputQueues,
        const std::vector<uint32_t> &inToOutIdxList, uint32_t queueDepth = UDF_ST_QUEUE_MAX_DEPTH)
    {
        ff::udf::UdfModelDef modelDef;
        CreateUdfModel(modelDef, "UdfExchangeQueues", __FILE__, {});
        auto udfDef = modelDef.mutable_udf_def(0);

        auto protoAttrs = udfDef->mutable_attrs();
        ff::udf::AttrValue value;
        auto array = value.mutable_array();
        for (uint32_t inToOutIdx:inToOutIdxList) {
            array->add_i(inToOutIdx);
        }
        protoAttrs->insert({"in_to_out_idx_list", value});
        auto protoPath = WriteProto(modelDef, "exchange_queues.pb");
        ff::deployer::ExecutorRequest_BatchLoadModelMessage batchLoadModelReq;

        for (size_t idx = 0; idx < inToOutIdxList.size(); ++idx) {
            auto inputQid = CreateQueue(queueDepth);
            auto outputQid = CreateQueue(queueDepth);
            recordQueueIds.emplace_back(inputQid);
            recordQueueIds.emplace_back(outputQid);
            inputQueues.emplace_back(inputQid);
            outputQueues.emplace_back(outputQid);
        }
        AddModelToBatchModel(batchLoadModelReq, protoPath, inputQueues, outputQueues);
        auto *input_align_attrs = batchLoadModelReq.mutable_models(0)->mutable_input_align_attrs();
        input_align_attrs->set_align_max_cache_num(100);
        input_align_attrs->set_align_timeout(10000);
        input_align_attrs->set_drop_when_not_align(false);
        return WriteProto(batchLoadModelReq, "exchange_queues_batch_model.pb");
    }

protected:
    std::vector<uint32_t> recordQueueIds;
    uint32_t reqQueueId;
    uint32_t rspQueueId;
};

TEST_F(MultiInOutSTest, basic_test)
{
    std::vector<uint32_t> inputQueues;
    std::vector<uint32_t> outputQueues;
    std::vector<uint32_t> inToOutIdxList = {3, 2, 1, 0};
    std::string batchModelPath = CreateModel(inputQueues, outputQueues, inToOutIdxList);

    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    std::vector<int64_t> shape = {1, 2, 3, 4};
    std::vector<float> floatValue = {0, 1.1, 2.2, 3.3, 4.4};
    std::vector<float> expectValue(floatValue.size());
    for (size_t i = 0; i < inputQueues.size(); ++i) {
        DataEnqueue(inputQueues[i], shape, TensorDataType::DT_FLOAT, floatValue[i]);
        expectValue[inToOutIdxList[i]] = floatValue[i];
    }

    constexpr uint32_t maxWaitSecond = 120;
    for (size_t i = 0; i < outputQueues.size(); i++) {
        void *outMbufPtr = nullptr;
        uint32_t waitSecond = 0;
        while (waitSecond < maxWaitSecond) {
            auto drvRet = halQueueDeQueue(0, outputQueues[i], &outMbufPtr);
            if (drvRet == DRV_ERROR_NONE) {
                break;
            } else if (drvRet == DRV_ERROR_QUEUE_EMPTY) {
                sleep(1);
                waitSecond++;
                continue;
            } else {
                break;
            }
        }
        ASSERT_NE(outMbufPtr, nullptr);
        Mbuf *outMbuf = (Mbuf *)outMbufPtr;
        std::vector<float> expectOutput(CalcElementCnt(shape) ,expectValue[i]);
        CheckMbufData(outMbuf, shape, TensorDataType::DT_FLOAT, expectOutput.data(), expectOutput.size());
        halMbufFree(outMbuf);
    }

    executor.Stop();
    executor.WaitForStop();
}

TEST_F(MultiInOutSTest, basic_test_need_align)
{
    std::vector<uint32_t> inputQueues;
    std::vector<uint32_t> outputQueues;
    std::vector<uint32_t> inToOutIdxList = {3, 2, 1, 0};
    std::string batchModelPath = CreateModel(inputQueues, outputQueues, inToOutIdxList);

    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    std::vector<int64_t> shape = {1, 2, 3, 4};
    std::vector<float> floatValue = {0, 1.1, 2.2, 3.3, 4.4};
    std::vector<float> expectValue(floatValue.size());
    for (size_t i = 0; i < inputQueues.size(); ++i) {
        expectValue[inToOutIdxList[i]] = floatValue[i];
    }

    std::set<uint64_t> transIdSet;
    constexpr uint64_t TEST_COUNT = 5;
    for (uint64_t transId = 0; transId < TEST_COUNT; ++transId) {
        transIdSet.emplace(transId);
        DataEnqueue(inputQueues[0], shape, TensorDataType::DT_FLOAT, floatValue[0], transId, 1);
        DataEnqueue(inputQueues[1], shape, TensorDataType::DT_FLOAT, floatValue[1], (transId + 1) % TEST_COUNT, 1);
        DataEnqueue(inputQueues[2], shape, TensorDataType::DT_FLOAT, floatValue[2], (transId + 2) % TEST_COUNT, 1);
        DataEnqueue(inputQueues[3], shape, TensorDataType::DT_FLOAT, floatValue[3], (transId + 3) % TEST_COUNT, 1);
    }

    constexpr uint32_t maxWaitSecond = 120;
    std::set<uint64_t> allOutTransIdSet;
    for (uint64_t testIdx = 0; testIdx < TEST_COUNT; ++testIdx) {
        std::set<uint64_t> transIdPerOut;
        for (size_t i = 0; i < outputQueues.size(); i++) {
            void *outMbufPtr = nullptr;
            uint32_t waitSecond = 0;
            while (waitSecond < maxWaitSecond) {
                auto drvRet = halQueueDeQueue(0, outputQueues[i], &outMbufPtr);
                if (drvRet == DRV_ERROR_NONE) {
                    break;
                } else if (drvRet == DRV_ERROR_QUEUE_EMPTY) {
                    sleep(1);
                    waitSecond++;
                    continue;
                } else {
                    break;
                }
            }
            ASSERT_NE(outMbufPtr, nullptr);
            Mbuf *outMbuf = (Mbuf *)outMbufPtr;
            std::vector<float> expectOutput(CalcElementCnt(shape), expectValue[i]);
            CheckMbufData(outMbuf, shape, TensorDataType::DT_FLOAT, expectOutput.data(), expectOutput.size());
            transIdPerOut.emplace(GetMbufTransId(outMbuf));
            halMbufFree(outMbuf);
        }
        EXPECT_EQ(transIdPerOut.size(), 1);
        allOutTransIdSet.insert(transIdPerOut.cbegin(), transIdPerOut.cend());
    }
    EXPECT_EQ(transIdSet, allOutTransIdSet);
    executor.Stop();
    executor.WaitForStop();
}

TEST_F(MultiInOutSTest, basic_test_align_pad_empty_tensor)
{
    std::vector<uint32_t> inputQueues;
    std::vector<uint32_t> outputQueues;
    std::vector<uint32_t> inToOutIdxList = {3, 2, 1, 0};
    std::string batchModelPath = CreateModel(inputQueues, outputQueues, inToOutIdxList, 256);

    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    std::vector<int64_t> shape = {1, 2, 3, 4};
    std::vector<float> floatValue = {0, 1.1, 2.2, 3.3, 4.4};
    std::vector<float> expectValue(floatValue.size());
    for (size_t i = 0; i < inputQueues.size(); ++i) {
        expectValue[inToOutIdxList[i]] = floatValue[i];
    }

    constexpr uint64_t TEST_COUNT = 100;
    for (uint64_t transId = 0; transId < TEST_COUNT; ++transId) {
        DataEnqueue(inputQueues[0], shape, TensorDataType::DT_FLOAT, floatValue[0], transId, 1);
        DataEnqueue(inputQueues[1], shape, TensorDataType::DT_FLOAT, floatValue[1], transId, 1);
        DataEnqueue(inputQueues[2], shape, TensorDataType::DT_FLOAT, floatValue[2], 1000 + transId, 1);
        DataEnqueue(inputQueues[3], shape, TensorDataType::DT_FLOAT, floatValue[3], transId, 1);
    }

    constexpr uint32_t maxWaitSecond = 120;
    for (size_t i = 0; i < outputQueues.size(); i++) {
        void *outMbufPtr = nullptr;
        uint32_t waitSecond = 0;
        while (waitSecond < maxWaitSecond) {
            auto drvRet = halQueueDeQueue(0, outputQueues[i], &outMbufPtr);
            if (drvRet == DRV_ERROR_NONE) {
                break;
            } else if (drvRet == DRV_ERROR_QUEUE_EMPTY) {
                sleep(1);
                waitSecond++;
                continue;
            } else {
                break;
            }
        }
        ASSERT_NE(outMbufPtr, nullptr);
        Mbuf *outMbuf = (Mbuf *)outMbufPtr;
        if (i != inToOutIdxList[2]) {
            std::vector<float> expectOutput(CalcElementCnt(shape), expectValue[i]);
            CheckMbufData(outMbuf, shape, TensorDataType::DT_FLOAT, expectOutput.data(), expectOutput.size());
        } else {
            const auto *headMsg = GetMbufHeadMsg(outMbuf);
            EXPECT_EQ(headMsg->ret_code, FLOW_FUNC_ERR_DATA_ALIGN_FAILED);
        }
        halMbufFree(outMbuf);
    }
    executor.Stop();
    executor.WaitForStop();
}

TEST_F(MultiInOutSTest, basic_test_input_queue_not_exist)
{
    std::vector<uint32_t> inputQueues;
    std::vector<uint32_t> outputQueues;
    std::vector<uint32_t> inToOutIdxList = {3, 2, 1, 0};
    std::string batchModelPath = CreateModel(inputQueues, outputQueues, inToOutIdxList);

    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    // enqueue to submit not empty event.
    std::vector<int64_t> shape = {1, 2, 3, 4};
    std::vector<float> floatValue = {0, 1.1, 2.2, 3.3, 4.4};
    for (size_t i = 0; i < inputQueues.size(); ++i) {
        DataEnqueue(inputQueues[i], shape, TensorDataType::DT_FLOAT, floatValue[i]);
        if (i == 0) {
            // wait for flow func init.
            sleep(1);
            // Destroy one InputQueue
            DestroyQueue(inputQueues.back());
        }
    }

    // as some input queue error, executor will auto exit
    executor.WaitForStop();
}


TEST_F(MultiInOutSTest, basic_test_output_queue_not_exist)
{
    std::vector<uint32_t> inputQueues;
    std::vector<uint32_t> outputQueues;
    std::vector<uint32_t> inToOutIdxList = {3, 2, 1, 0};
    std::string batchModelPath = CreateModel(inputQueues, outputQueues, inToOutIdxList);

    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    std::vector<int64_t> shape = {1, 2, 3, 4};
    std::vector<float> floatValue = {0, 1.1, 2.2, 3.3, 4.4};
    for (size_t i = 0; i < inputQueues.size(); ++i) {
        DataEnqueue(inputQueues[i], shape, TensorDataType::DT_FLOAT, floatValue[i]);
        if (i == 0) {
            // wait for flow func init.
            sleep(1);
            // Destroy one outputQueue
            DestroyQueue(outputQueues.back());
        }
    }

    executor.WaitForStop();
}

TEST_F(MultiInOutSTest, raw_data_basic_test)
{
    std::vector<uint32_t> inputQueues;
    std::vector<uint32_t> outputQueues;
    std::vector<uint32_t> inToOutIdxList = {1, 0};
    std::string batchModelPath = CreateModel(inputQueues, outputQueues, inToOutIdxList);

    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    float data1[4] = {1.1, 2.1, 3.1, 4.1};
    uint16_t data2[4] = {1, 2, 3, 4};
    auto mbufMsg1 = MbufFlowMsg::AllocRawDataMsg(sizeof(data1), 0);
    EXPECT_NE(mbufMsg1, nullptr);
    const auto &mbufMsgMbufInfo1 = mbufMsg1->GetMbufInfo();
    auto mbufMsg2 = MbufFlowMsg::AllocRawDataMsg(sizeof(data2), 0);
    EXPECT_NE(mbufMsg2, nullptr);
    const auto &mbufMsgMbufInfo2 = mbufMsg2->GetMbufInfo();
    EXPECT_NE(mbufMsgMbufInfo1.mbuf_addr, nullptr);
    EXPECT_GE(mbufMsgMbufInfo1.mbuf_len, sizeof(data1));
    memcpy_s(mbufMsgMbufInfo1.mbuf_addr, mbufMsgMbufInfo1.mbuf_len, data1, sizeof(data1));
    EXPECT_NE(mbufMsgMbufInfo2.mbuf_addr, nullptr);
    EXPECT_GE(mbufMsgMbufInfo2.mbuf_len, sizeof(data2));
    memcpy_s(mbufMsgMbufInfo2.mbuf_addr, mbufMsgMbufInfo2.mbuf_len, data2, sizeof(data2));

    Mbuf *mbuf1Ref = nullptr;
    halMbufCopyRef(mbufMsg1->GetMbuf(), &mbuf1Ref);
    Mbuf *mbuf2Ref = nullptr;
    halMbufCopyRef(mbufMsg2->GetMbuf(), &mbuf2Ref);

    halQueueEnQueue(0, inputQueues[0], mbuf1Ref);
    halQueueEnQueue(0, inputQueues[1], mbuf2Ref);

    constexpr uint32_t maxWaitSecond = 30;
    for (size_t i = 0; i < outputQueues.size(); i++) {
        void *outMbufPtr = nullptr;
        uint32_t waitSecond = 0;
        while (waitSecond < maxWaitSecond) {
            auto drvRet = halQueueDeQueue(0, outputQueues[i], &outMbufPtr);
            if (drvRet == DRV_ERROR_NONE) {
                break;
            } else if (drvRet == DRV_ERROR_QUEUE_EMPTY) {
                sleep(1);
                waitSecond++;
                continue;
            } else {
                break;
            }
        }
        ASSERT_NE(outMbufPtr, nullptr);
        Mbuf *outMbuf = (Mbuf *)outMbufPtr;
        if (i == 0) {
            CheckMbufData(outMbuf, data2, sizeof(data2)/sizeof(data2[0]));
        } else {
            CheckMbufData(outMbuf, data1, sizeof(data1)/sizeof(data1[0]));
        }
        halMbufFree(outMbuf);
    }

    executor.Stop();
    executor.WaitForStop();
}

TEST_F(MultiInOutSTest, multi_loop_test_part_input)
{
    std::vector<uint32_t> inputQueues;
    std::vector<uint32_t> outputQueues;
    std::vector<uint32_t> inToOutIdxList = {3, 2, 1, 0};
    std::string batchModelPath = CreateModel(inputQueues, outputQueues, inToOutIdxList);

    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    std::vector<int64_t> shape = {1, 2, 3, 4};
    std::vector<float> floatValue = {0, 1.1, 2.2, 3.3, 4.4};
    std::vector<float> expectValue(floatValue.size());
    for (size_t i = 0; i < inputQueues.size(); ++i) {
        DataEnqueue(inputQueues[i], shape, TensorDataType::DT_FLOAT, floatValue[i]);
        expectValue[inToOutIdxList[i]] = floatValue[i];
    }

    constexpr uint32_t maxWaitSecond = 120;
    for (size_t i = 0; i < outputQueues.size(); i++) {
        void *outMbufPtr = nullptr;
        uint32_t waitSecond = 0;
        while (waitSecond < maxWaitSecond) {
            auto drvRet = halQueueDeQueue(0, outputQueues[i], &outMbufPtr);
            if (drvRet == DRV_ERROR_NONE) {
                break;
            } else if (drvRet == DRV_ERROR_QUEUE_EMPTY) {
                sleep(1);
                waitSecond++;
                continue;
            } else {
                break;
            }
        }
        ASSERT_NE(outMbufPtr, nullptr);
        Mbuf *outMbuf = (Mbuf *)outMbufPtr;
        std::vector<float> expectOutput(CalcElementCnt(shape) ,expectValue[i]);
        CheckMbufData(outMbuf, shape, TensorDataType::DT_FLOAT, expectOutput.data(), expectOutput.size());
        halMbufFree(outMbuf);
    }
    executor.Stop();
    executor.WaitForStop();
}

TEST_F(MultiInOutSTest, multi_loop_test_one_by_one)
{
    std::vector<uint32_t> inputQueues;
    std::vector<uint32_t> outputQueues;
    std::vector<uint32_t> inToOutIdxList = {3, 2, 1, 0};
    std::string batchModelPath = CreateModel(inputQueues, outputQueues, inToOutIdxList);

    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    int32_t loopNum = 20;
    while ((loopNum--) > 0) {
        std::vector<int64_t> shape = {1, 2, 3, 4};
        std::vector<float> floatValue = {0, 1.1, 2.2, 3.3, 4.4};
        std::vector<float> expectValue(floatValue.size());
        for (size_t i = 0; i < inputQueues.size(); ++i) {
            DataEnqueue(inputQueues[i], shape, TensorDataType::DT_FLOAT, floatValue[i]);
            expectValue[inToOutIdxList[i]] = floatValue[i];
        }

        constexpr uint32_t maxWaitSecond = 120;
        for (size_t i = 0; i < outputQueues.size(); i++) {
            void *outMbufPtr = nullptr;
            uint32_t waitSecond = 0;
            while (waitSecond < maxWaitSecond) {
                auto drvRet = halQueueDeQueue(0, outputQueues[i], &outMbufPtr);
                if (drvRet == DRV_ERROR_NONE) {
                    break;
                } else if (drvRet == DRV_ERROR_QUEUE_EMPTY) {
                    sleep(1);
                    waitSecond++;
                    continue;
                } else {
                    break;
                }
            }
            ASSERT_NE(outMbufPtr, nullptr);
            Mbuf *outMbuf = (Mbuf *)outMbufPtr;
            std::vector<float> expectOutput(CalcElementCnt(shape) ,expectValue[i]);
            CheckMbufData(outMbuf, shape, TensorDataType::DT_FLOAT, expectOutput.data(), expectOutput.size());
            halMbufFree(outMbuf);
        }
    }
    executor.Stop();
    executor.WaitForStop();
}
}
