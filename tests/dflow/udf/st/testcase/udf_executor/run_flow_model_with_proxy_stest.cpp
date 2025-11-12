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
#include "config/global_config.h"
#include "config/global_config.h"

namespace FlowFunc {
class RunFlowModelWithProxySTest : public testing::Test {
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
        GlobalMockObject::verify();
        GlobalConfig::Instance().SetMessageQueueIds(UINT32_MAX, UINT32_MAX);
    }

    void SetQueueAttr(::ff::deployer::ExecutorRequest_QueueAttrs *queueAttr, uint32_t qid,
        int32_t deviceType = Common::kDeviceTypeCpu, int32_t deviceId = 0)
    {
        queueAttr->set_queue_id(qid);
        queueAttr->set_device_type(deviceType);
        queueAttr->set_device_id(deviceId);
    }

    ff::deployer::ExecutorRequest_ModelQueuesAttrs CreateModelQueues(bool linkModelOutToIn, int32_t deviceType)
    {
        ff::deployer::ExecutorRequest_ModelQueuesAttrs modelQueuesAttrs;
        auto inputQid1 = CreateQueue();
        auto inputQid2 = CreateQueue();
        auto outputQid1 = CreateQueue();
        auto outputQid2 = CreateQueue();
        recordQueueIds.emplace_back(inputQid1);
        recordQueueIds.emplace_back(inputQid2);
        recordQueueIds.emplace_back(outputQid1);
        recordQueueIds.emplace_back(outputQid2);
        if (linkModelOutToIn) {
            LinkQueueInTest(outputQid1, inputQid1);
            LinkQueueInTest(outputQid2, inputQid2);
        }

        for (auto inputQid : {inputQid1, inputQid2}) {
            auto inputQueueAttr = modelQueuesAttrs.add_input_queues_attrs();
            SetQueueAttr(inputQueueAttr, inputQid, deviceType);
        }

        for (auto outputQid : {outputQid1, outputQid2}) {
            auto outputQueueAttr = modelQueuesAttrs.add_output_queues_attrs();
            SetQueueAttr(outputQueueAttr, outputQid, deviceType);
        }
        return modelQueuesAttrs;
    }

    std::string CreateModelForRunFlowModel(std::vector<uint32_t> &inputQueues, std::vector<uint32_t> &outputQueues,
        bool linkModelOutToIn, int32_t deviceType = Common::kDeviceTypeCpu)
    {
        std::map<AscendString, ff::udf::AttrValue> attrs;
        ff::udf::UdfModelDef modelDef;
        CreateUdfModel(modelDef, "ST_FlowFuncCallNn", __FILE__, {});

        auto protoPath = WriteProto(modelDef, "st_call_nn.pb");
        ff::deployer::ExecutorRequest_BatchLoadModelMessage batchLoadModelReq;

        for (size_t idx = 0; idx < 2; ++idx) {
            auto inputQid = CreateQueue();
            auto outputQid = CreateQueue();
            recordQueueIds.emplace_back(inputQid);
            recordQueueIds.emplace_back(outputQid);
            inputQueues.emplace_back(inputQid);
            outputQueues.emplace_back(outputQid);
        }

        AddModelToBatchModel(batchLoadModelReq, protoPath, inputQueues, outputQueues);
        auto invoked_model_queues = batchLoadModelReq.mutable_models(0)->mutable_invoked_model_queues_attrs();
        (*invoked_model_queues)["float_model_key"] = CreateModelQueues(linkModelOutToIn, deviceType);
        (*invoked_model_queues)["other_model_key"] = CreateModelQueues(linkModelOutToIn, deviceType);

        return WriteProto(batchLoadModelReq, "exchange_queues_batch_model.pb");
    }

protected:
    std::vector<uint32_t> recordQueueIds;
    uint32_t reqQueueId;
    uint32_t rspQueueId;
};

TEST_F(RunFlowModelWithProxySTest, basic_test)
{
    std::vector<uint32_t> inputQueues;
    std::vector<uint32_t> outputQueues;
    std::string batchModelPath = CreateModelForRunFlowModel(inputQueues, outputQueues, true, Common::kDeviceTypeNpu);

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
    }

    constexpr uint32_t maxWaitSecond = 2;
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
        std::vector<float> expectOutput(CalcElementCnt(shape) ,floatValue[i]);
        CheckMbufData(outMbuf, shape, TensorDataType::DT_FLOAT, expectOutput.data(), expectOutput.size());
        halMbufFree(outMbuf);
    }

    executor.Stop();
    executor.WaitForStop();
}

TEST_F(RunFlowModelWithProxySTest, run_flow_model_timeout)
{
    std::vector<uint32_t> inputQueues;
    std::vector<uint32_t> outputQueues;
    std::string batchModelPath = CreateModelForRunFlowModel(inputQueues, outputQueues, false, Common::kDeviceTypeNpu);

    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    std::vector<int64_t> shape = {1, 2, 3, 4};
    std::vector<int32_t> intValue = {0, 1, 2, 3, 4};
    for (size_t i = 0; i < inputQueues.size(); ++i) {
        DataEnqueue(inputQueues[i], shape, TensorDataType::DT_INT32, intValue[i]);
    }

    constexpr uint32_t maxWaitSecond = 2;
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
        ASSERT_EQ(outMbufPtr, nullptr);
    }
    // call nn timeout proc return failed, will auto stop.
    executor.WaitForStop();
}
}