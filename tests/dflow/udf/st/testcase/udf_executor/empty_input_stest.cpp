/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include <list>
#include "gtest/gtest.h"
#include "securec.h"
#include "utils/udf_utils.h"
#include "stub/udf_stub.h"
#include "common/data_utils.h"
#include "execute/flow_func_executor.h"
#include "model/flow_func_model.h"
#include "flow_func/meta_multi_func.h"
#include "config/global_config.h"

namespace FlowFunc {
namespace {
class EmptyInputFlowFuncStub : public MetaMultiFunc {
public:
    EmptyInputFlowFuncStub() = default;

    ~EmptyInputFlowFuncStub() override = default;

    int32_t EmptyInputProc1(
        const std::shared_ptr<MetaRunContext> &runContext, const std::vector<std::shared_ptr<FlowMsg>> &inputFlowMsgs)
    {
        ++emptyProcCount;
        usleep(200 * 1000);
        return FLOW_FUNC_SUCCESS;
    }

    int32_t EmptyInputProc2(
        const std::shared_ptr<MetaRunContext> &runContext, const std::vector<std::shared_ptr<FlowMsg>> &inputFlowMsgs)
    {
        EXPECT_EQ(inputFlowMsgs[0]->GetTensor()->GetDataSize(), sizeof(int32_t));
        auto data = static_cast<int32_t *>(inputFlowMsgs[0]->GetTensor()->GetData());
        if (data != nullptr) {
            *data = emptyProcCount.load();
        }
        return runContext->SetOutput(0, inputFlowMsgs[0]);
    }

private:
    std::atomic_int32_t emptyProcCount{0};
};
FLOW_FUNC_REGISTRAR(EmptyInputFlowFuncStub)
    .RegProcFunc("empty_input_proc1", &EmptyInputFlowFuncStub::EmptyInputProc1)
    .RegProcFunc("empty_input_proc2", &EmptyInputFlowFuncStub::EmptyInputProc2);
}
class EmptyInputSTest : public testing::Test {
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

    std::string CreateEmptyInputModel(std::vector<uint32_t> &inputQueues, std::vector<uint32_t> &outputQueues,
        uint32_t queueDepth = UDF_ST_QUEUE_MAX_DEPTH)
    {
        ff::udf::UdfModelDef modelDef;
        const std::map<std::string, std::vector<uint32_t>> funcInputMaps = {{"empty_input_proc1", {}},
                                                                            {"empty_input_proc2", {0}}};
        CreateUdfModel(modelDef, "EmptyInputSTest", __FILE__, {}, false, funcInputMaps);
        auto protoPath = WriteProto(modelDef, "empty_input.pb");
        ff::deployer::ExecutorRequest_BatchLoadModelMessage batchLoadModelReq;

        auto inputQid = CreateQueue(queueDepth);
        auto outputQid = CreateQueue(queueDepth);
        recordQueueIds.emplace_back(inputQid);
        recordQueueIds.emplace_back(outputQid);
        inputQueues.emplace_back(inputQid);
        outputQueues.emplace_back(outputQid);

        AddModelToBatchModel(batchLoadModelReq, protoPath, inputQueues, outputQueues);
        return WriteProto(batchLoadModelReq, "empty_input_batch_model.pb");
    }

protected:
    std::vector<uint32_t> recordQueueIds;
    uint32_t reqQueueId;
    uint32_t rspQueueId;
};

TEST_F(EmptyInputSTest, basic_test)
{
    std::vector<uint32_t> inputQueues;
    std::vector<uint32_t> outputQueues;
    std::string batchModelPath = CreateEmptyInputModel(inputQueues, outputQueues);

    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    std::vector<int64_t> shape = {};
    int32_t inputValue = 0;
    for (size_t i = 0; i < inputQueues.size(); ++i) {
        DataEnqueue(inputQueues[i], shape, TensorDataType::DT_INT32, inputValue);
    }

    constexpr uint32_t maxWaitSecond = 10;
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
        const int32_t *outData = nullptr;
        uint32_t dataNum = 0;
        GetMbufDataAndLen(outMbuf, outData, dataNum);
        EXPECT_NE(outData, nullptr);
        EXPECT_EQ(dataNum, 1);
        if (dataNum == 1) {
            EXPECT_NE(outData[0], 0);
        }
        halMbufFree(outMbuf);
    }

    executor.Stop();
    executor.WaitForStop();
}
}
