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
#include "common/scope_guard.h"
#define private public
#include "execute/flow_func_executor.h"
#include "model/flow_func_model.h"
#include "mockcpp/mockcpp.hpp"
#undef private
#include "config/global_config.h"

namespace FlowFunc {
class MultiFlowFuncSTest : public testing::Test {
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
    }

    ff::deployer::ExecutorRequest_ModelQueuesAttrs CreateModelQueueIds(bool linkModelOutToIn)
    {
        ff::deployer::ExecutorRequest_ModelQueuesAttrs modelQueueIds;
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

        auto input_queue_attr1 = modelQueueIds.add_input_queues_attrs();
        input_queue_attr1->set_device_id(0);
        input_queue_attr1->set_device_type(0);
        input_queue_attr1->set_queue_id(inputQid1);

        auto input_queue_attr2 = modelQueueIds.add_input_queues_attrs();
        input_queue_attr2->set_device_id(0);
        input_queue_attr2->set_device_type(0);
        input_queue_attr2->set_queue_id(inputQid2);

        auto output_queue_attr1 = modelQueueIds.add_output_queues_attrs();
        output_queue_attr1->set_device_id(0);
        output_queue_attr1->set_device_type(0);
        output_queue_attr1->set_queue_id(outputQid1);

        auto output_queue_attr2 = modelQueueIds.add_output_queues_attrs();
        output_queue_attr2->set_device_id(0);
        output_queue_attr2->set_device_type(0);
        output_queue_attr2->set_queue_id(outputQid2);
        return modelQueueIds;
    }

    std::string CreateBatchModel(std::vector<uint32_t> &multiInputsQid, std::vector<uint32_t> &multiOutputsQid,
        std::vector<uint32_t> &singleInputsQid, std::vector<uint32_t> &singleOutputsQid,
        const std::map<AscendString, ff::udf::AttrValue> &attrs = {}, const bool report_status = false,
        const bool catch_exceptions = false, std::vector<uint32_t> statusOutputQueues = {},
        std::vector<uint32_t> logicInputQueues = {})
    {
        ff::udf::UdfModelDef multiFuncModelDef;
        for (size_t i = 0; i < multiInputsQid.size(); ++i) {
            multiInputsQid[i] = CreateQueue();
        }
        recordQueueIds.insert(recordQueueIds.end(), multiInputsQid.begin(), multiInputsQid.end());
        for (size_t i = 0; i < multiOutputsQid.size(); ++i) {
            multiOutputsQid[i] = CreateQueue(UDF_ST_QUEUE_MAX_DEPTH * 2);
        }
        recordQueueIds.insert(recordQueueIds.end(), multiOutputsQid.begin(), multiOutputsQid.end());
        for (size_t i = 0; i < statusOutputQueues.size(); ++i) {
            statusOutputQueues[i] = CreateQueue();
        }
        recordQueueIds.insert(recordQueueIds.end(), statusOutputQueues.begin(), statusOutputQueues.end());
        std::map<std::string, std::vector<uint32_t>> inputMaps;
        // 4 inputs:
        inputMaps["Proc1"] = {0, 1};
        inputMaps["Proc2"] = {2, 3};

        std::map<std::string, std::vector<uint32_t>> outputMaps;
        // 2 outputs:
        outputMaps["Proc1"] = {0, 1};
        outputMaps["Proc2"] = {0, 1};

        ff::udf::AttrValue dataType;
        dataType.set_type((uint32_t)TensorDataType::DT_UINT32);
        attrs["out_type"] = dataType;

        ff::udf::AttrValue reInitAttr;
        reInitAttr.set_b(true);
        attrs["need_re_init_attr"] = reInitAttr;

        CreateUdfModel(multiFuncModelDef, "Proc1", "Inst_Proc1", attrs, false, inputMaps, outputMaps);

        auto multiFuncProtoPath = WriteProto(multiFuncModelDef, "MultiFlowFuncSt.pb");
        ff::deployer::ExecutorRequest_BatchLoadModelMessage batchLoadModelReq;
        AddModelToBatchModel(batchLoadModelReq, multiFuncProtoPath, multiInputsQid, multiOutputsQid, {},
            Common::kDeviceTypeCpu, report_status, catch_exceptions, statusOutputQueues, logicInputQueues);

        // multifunc register single func
        if (!singleInputsQid.empty()) {
            ff::udf::UdfModelDef singleModelDef;
            for (size_t i = 0; i < singleInputsQid.size(); ++i) {
                singleInputsQid[i] = CreateQueue();
            }

            recordQueueIds.insert(recordQueueIds.end(), singleInputsQid.begin(), singleInputsQid.end());
            for (size_t i = 0; i < singleOutputsQid.size(); ++i) {
                singleOutputsQid[i] = CreateQueue();
            }
            recordQueueIds.insert(recordQueueIds.end(), singleOutputsQid.begin(), singleOutputsQid.end());
            for (size_t i = 0; i < statusOutputQueues.size(); ++i) {
                statusOutputQueues[i] = CreateQueue();
            }
            recordQueueIds.insert(recordQueueIds.end(), statusOutputQueues.begin(), statusOutputQueues.end());
            CreateUdfModel(singleModelDef, "SingleProc", "Inst_SingleProc", attrs, false);
            auto singleProtoPath = WriteProto(singleModelDef, "SingleFlowFuncSt.pb");
            AddModelToBatchModel(batchLoadModelReq, singleProtoPath, singleInputsQid, singleOutputsQid, {},
                Common::kDeviceTypeCpu, report_status, catch_exceptions, statusOutputQueues, logicInputQueues);
        }
        return WriteProto(batchLoadModelReq, "batchModels.pb");
    }

    std::string CreateSingleFuncBatchModel(std::vector<uint32_t> &inputsQid, std::vector<uint32_t> &outputsQid,
        const std::map<AscendString, ff::udf::AttrValue> &attrs, const bool report_status,
        std::vector<uint32_t> &statusOutputQueues, std::vector<uint32_t> &logicInputQueues)
    {
        ff::udf::UdfModelDef modelDef;
        for (size_t i = 0; i < inputsQid.size(); ++i) {
            inputsQid[i] = CreateQueue();
        }
        recordQueueIds.insert(recordQueueIds.end(), inputsQid.begin(), inputsQid.end());
        for (size_t i = 0; i < outputsQid.size(); ++i) {
            outputsQid[i] = CreateQueue();
        }
        recordQueueIds.insert(recordQueueIds.end(), outputsQid.begin(), outputsQid.end());

        for (size_t i = 0; i < statusOutputQueues.size(); ++i) {
            statusOutputQueues[i] = CreateQueue();
        }
        recordQueueIds.insert(recordQueueIds.end(), statusOutputQueues.begin(), statusOutputQueues.end());

        ff::udf::AttrValue dataType;
        dataType.set_type((uint32_t)TensorDataType::DT_UINT32);
        attrs["out_type"] = dataType;
        CreateUdfModel(modelDef, "SingleProc", __FILE__, attrs, false);
        auto protoPath = WriteProto(modelDef, "FlowFuncSt.pb");
        ff::deployer::ExecutorRequest_BatchLoadModelMessage batchLoadModelReq;
        AddModelToBatchModel(batchLoadModelReq, protoPath, inputsQid, outputsQid,
            {}, Common::kDeviceTypeCpu, report_status, false, statusOutputQueues, logicInputQueues);
        return WriteProto(batchLoadModelReq, "batchModels.pb");
    }

    std::string CreateStreamInputBatchModel(std::vector<uint32_t> &inputsQid, std::vector<uint32_t> &outputsQid,
        const std::map<AscendString, ff::udf::AttrValue> &attrs)
    {
        ff::udf::UdfModelDef modelDef;
        for (size_t i = 0; i < inputsQid.size(); ++i) {
            inputsQid[i] = CreateQueue();
        }
        recordQueueIds.insert(recordQueueIds.end(), inputsQid.begin(), inputsQid.end());
        for (size_t i = 0; i < outputsQid.size(); ++i) {
            outputsQid[i] = CreateQueue();
        }
        recordQueueIds.insert(recordQueueIds.end(), outputsQid.begin(), outputsQid.end());

        ff::udf::AttrValue dataType;
        dataType.set_type((uint32_t)TensorDataType::DT_UINT32);
        attrs["out_type"] = dataType;
        CreateUdfModel(modelDef, "StreamInputProc", __FILE__, attrs, false, {}, {}, {}, true);
        auto protoPath = WriteProto(modelDef, "StreamInputProc.pb");
        ff::deployer::ExecutorRequest_BatchLoadModelMessage batchLoadModelReq;
        AddModelToBatchModel(batchLoadModelReq, protoPath, inputsQid, outputsQid);
        return WriteProto(batchLoadModelReq, "batchModels.pb");
    }

    std::string CreateCallNnFlowModel(
        std::vector<uint32_t> &inputQueues, std::vector<uint32_t> &outputQueues, bool linkModelOutToIn)
    {
        ff::udf::UdfModelDef modelDef;
        // 2 inputs:
        std::map<std::string, std::vector<uint32_t>> inputMaps;
        inputMaps["CallNnProc1"] = {0, 1};

        std::map<std::string, std::vector<uint32_t>> outputMaps;
        // 2 outputs:
        outputMaps["CallNnProc1"] = {0, 1};

        CreateUdfModel(modelDef, "CallNnProc1", __FILE__, {}, false, inputMaps, outputMaps);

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
        (*invoked_model_queues)["float_model_key"] = CreateModelQueueIds(linkModelOutToIn);
        (*invoked_model_queues)["other_model_key"] = CreateModelQueueIds(linkModelOutToIn);

        return WriteProto(batchLoadModelReq, "exchange_queues_batch_model.pb");
    }

    std::string CreateAbnormalBatchModel(std::vector<uint32_t> &multiInputsQid, std::vector<uint32_t> &multiOutputsQid,
        uint32_t inputsNum, uint32_t outputsNum, const std::map<AscendString, ff::udf::AttrValue> &attrs = {})
    {
        ff::udf::UdfModelDef multiFuncModelDef;
        for (size_t i = 0; i < multiInputsQid.size(); ++i) {
            multiInputsQid[i] = CreateQueue();
        }
        recordQueueIds.insert(recordQueueIds.end(), multiInputsQid.begin(), multiInputsQid.end());
        for (size_t i = 0; i < multiOutputsQid.size(); ++i) {
            multiOutputsQid[i] = CreateQueue();
        }
        recordQueueIds.insert(recordQueueIds.end(), multiOutputsQid.begin(), multiOutputsQid.end());
        std::map<std::string, std::vector<uint32_t>> inputMaps;
        // 4 inputs:
        inputMaps["Proc1"] = {0, 1};
        inputMaps["Proc2"] = {2, inputsNum};

        std::map<std::string, std::vector<uint32_t>> outputMaps;
        // 2 outputs:
        outputMaps["Proc1"] = {outputsNum};
        outputMaps["Proc2"] = {outputsNum};

        ff::udf::AttrValue dataType;
        dataType.set_type((uint32_t)TensorDataType::DT_UINT32);
        attrs["out_type"] = dataType;
        CreateUdfModel(multiFuncModelDef, "Proc1", __FILE__, attrs, false, inputMaps, outputMaps);

        auto multiFuncProtoPath = WriteProto(multiFuncModelDef, "MultiFlowFuncSt.pb");
        ff::deployer::ExecutorRequest_BatchLoadModelMessage batchLoadModelReq;
        AddModelToBatchModel(batchLoadModelReq, multiFuncProtoPath, multiInputsQid, multiOutputsQid);
        return WriteProto(batchLoadModelReq, "batchModels.pb");
    }

    std::string CreateRawDataBatchModel(std::vector<uint32_t> &inputQueues, std::vector<uint32_t> &outputQueues)
    {
        ff::udf::UdfModelDef modelDef;
        // 2 inputs:
        std::map<std::string, std::vector<uint32_t>> inputMaps;
        inputMaps["RawDataProc"] = {0, 1};

        std::map<std::string, std::vector<uint32_t>> outputMaps;
        // 2 outputs:
        outputMaps["RawDataProc"] = {0, 1};

        CreateUdfModel(modelDef, "RawDataProc", __FILE__, {}, false, inputMaps, outputMaps);

        auto protoPath = WriteProto(modelDef, "RawDataFlowFuncSt.pb");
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
        return WriteProto(batchLoadModelReq, "batchModels.pb");
    }

    std::string CreateInvalidFuncNameBatchModel(std::vector<uint32_t> &multiInputsQid,
        std::vector<uint32_t> &multiOutputsQid, uint32_t inputsNum, uint32_t outputsNum,
        const std::map<AscendString, ff::udf::AttrValue> &attrs = {})
    {
        ff::udf::UdfModelDef multiFuncModelDef;
        for (size_t i = 0; i < multiInputsQid.size(); ++i) {
            multiInputsQid[i] = CreateQueue();
        }
        recordQueueIds.insert(recordQueueIds.end(), multiInputsQid.begin(), multiInputsQid.end());
        for (size_t i = 0; i < multiOutputsQid.size(); ++i) {
            multiOutputsQid[i] = CreateQueue();
        }
        recordQueueIds.insert(recordQueueIds.end(), multiOutputsQid.begin(), multiOutputsQid.end());
        std::map<std::string, std::vector<uint32_t>> inputMaps;
        // 4 inputs:
        inputMaps["Invalid1"] = {0, 1};
        inputMaps["Invalid2"] = {2};

        std::map<std::string, std::vector<uint32_t>> outputMaps;
        // 2 outputs:
        outputMaps["Invalid1"] = {0};
        outputMaps["Invalid2"] = {0};

        ff::udf::AttrValue dataType;
        dataType.set_type((uint32_t)TensorDataType::DT_UINT32);
        attrs["out_type"] = dataType;
        CreateUdfModel(multiFuncModelDef, "Invalid1", __FILE__, attrs, false, inputMaps, outputMaps);

        auto multiFuncProtoPath = WriteProto(multiFuncModelDef, "MultiFlowFuncSt.pb");
        ff::deployer::ExecutorRequest_BatchLoadModelMessage batchLoadModelReq;
        AddModelToBatchModel(batchLoadModelReq, multiFuncProtoPath, multiInputsQid, multiOutputsQid);
        return WriteProto(batchLoadModelReq, "batchModels.pb");
    }

protected:
    std::vector<uint32_t> recordQueueIds;
    uint32_t reqQueueId;
    uint32_t rspQueueId;
};

TEST_F(MultiFlowFuncSTest, register_single_func)
{
    int32_t inNum = 2;
    int32_t outNum = 1;
    std::vector<uint32_t> inputQids(inNum, 0);
    std::vector<uint32_t> outputQids(outNum, 0);
    std::vector<uint32_t> statusOutputQueues(1, 0);
    std::vector<uint32_t> logicInputQueues(inNum, 0);
    std::map<AscendString, ff::udf::AttrValue> attrs;
    ff::udf::AttrValue reInitAttr;
    reInitAttr.set_b(true);
    attrs["need_re_init_attr"] = reInitAttr;
    std::string batchModelPath = CreateSingleFuncBatchModel(inputQids, outputQids, attrs,
        true, statusOutputQueues, logicInputQueues);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    MbufHeadMsg headMsg{0};
    std::vector<int64_t> shape = {1, 2};
    uint32_t inputValue[] = {11, 22};
    for (auto i = 0; i < inNum; i++) {
        DataEnqueue(inputQids[i], shape, TensorDataType::DT_UINT32, headMsg, inputValue);
    }

    for (size_t i = 0; i < outputQids.size(); i++) {
        void *outMbufPtr = nullptr;
        constexpr uint32_t maxWaitSecond = 120;
        uint32_t waitSecond = 0;
        while (waitSecond < maxWaitSecond) {
            auto drvRet = halQueueDeQueue(0, outputQids[i], &outMbufPtr);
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
        std::vector<uint32_t> expectOutput = {22, 44};
        CheckMbufData(outMbuf, shape, TensorDataType::DT_UINT32, expectOutput.data(), expectOutput.size());
        halMbufFree(outMbuf);
    }

    for (size_t i = 0; i < statusOutputQueues.size(); i++) {
        void *outMbufPtr = nullptr;
        constexpr uint32_t maxWaitSecond = 120;
        uint32_t waitSecond = 0;
        while (waitSecond < maxWaitSecond) {
            auto drvRet = halQueueDeQueue(0, statusOutputQueues[i], &outMbufPtr);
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
        halMbufFree(outMbuf);
    }

    executor.Stop();
    executor.WaitForStop();
    executor.Destroy();
}

TEST_F(MultiFlowFuncSTest, register_stream_input_func)
{
    GlobalConfig::Instance().SetAbnormalStatus(false);
    GlobalConfig::Instance().SetExitFlag(false);
    int32_t inNum = 2;
    int32_t outNum = 1;
    std::vector<uint32_t> inputQids(inNum, 0);
    std::vector<uint32_t> outputQids(outNum, 0);
    std::map<AscendString, ff::udf::AttrValue> attrs;
    ff::udf::AttrValue reInitAttr;
    reInitAttr.set_b(true);
    attrs["need_re_init_attr"] = reInitAttr;
    std::string batchModelPath = CreateStreamInputBatchModel(inputQids, outputQids, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ScopeGuard executorGuard([&executor]() {
        executor.Stop();
        executor.WaitForStop();
        executor.Destroy();
    });

    auto &processor = executor.func_processors_[0];
    EXPECT_EQ(processor->flow_msg_queues_.size(), 2);
    auto &inputFlowMsgQueue = processor->flow_msg_queues_[0];
    auto inputMbufFlowMsgQueue = std::dynamic_pointer_cast<MbufFlowMsgQueue>(inputFlowMsgQueue);
    auto qStatus = inputMbufFlowMsgQueue->StatusOk();
    EXPECT_TRUE(qStatus);
    auto qDepth = inputMbufFlowMsgQueue->Depth();
    EXPECT_EQ(qDepth, UDF_ST_QUEUE_MAX_DEPTH);
    auto qSize = inputMbufFlowMsgQueue->Size();
    EXPECT_EQ(qSize, 0);
    MbufHeadMsg headMsg{0};
    std::vector<int64_t> shape = {1, 2};
    uint32_t inputValue[] = {11, 22};
    for (auto i = 0; i < inNum; i++) {
        DataEnqueue(inputQids[i], shape, TensorDataType::DT_UINT32, headMsg, inputValue);
    }
    processor->DiscardAllInputData();

    for (auto i = 0; i < inNum; i++) {
        DataEnqueue(inputQids[i], shape, TensorDataType::DT_UINT32, headMsg, inputValue);
    }
    for (size_t i = 0; i < outputQids.size(); i++) {
        void *outMbufPtr = nullptr;
        constexpr uint32_t maxWaitSecond = 120;
        uint32_t waitSecond = 0;
        while (waitSecond < maxWaitSecond) {
            auto drvRet = halQueueDeQueue(0, outputQids[i], &outMbufPtr);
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
        std::vector<uint32_t> expectOutput = {22, 44};
        CheckMbufData(outMbuf, shape, TensorDataType::DT_UINT32, expectOutput.data(), expectOutput.size());
        halMbufFree(outMbuf);
    }
}

TEST_F(MultiFlowFuncSTest, register_multi_func_call_nn_test)
{
    std::vector<uint32_t> inputQueues;
    std::vector<uint32_t> outputQueues;
    std::string batchModelPath = CreateCallNnFlowModel(inputQueues, outputQueues, true);

    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    std::vector<int64_t> shape = {1, 2, 3, 4};
    std::vector<float> floatValue = {0, 1.1, 2.2, 3.3, 4.4};
    for (int64_t j = 0; j < UDF_ST_QUEUE_MAX_DEPTH; ++j) {
        for (size_t i = 0; i < inputQueues.size(); ++i) {
            DataEnqueue(inputQueues[i], shape, TensorDataType::DT_FLOAT, floatValue[i]);
        }
    }

    constexpr uint32_t maxWaitSecond = 2;
    for (int64_t j = 0; j < UDF_ST_QUEUE_MAX_DEPTH; ++j) {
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
            std::vector<float> expectOutput(CalcElementCnt(shape), floatValue[i]);
            CheckMbufData(outMbuf, shape, TensorDataType::DT_FLOAT, expectOutput.data(), expectOutput.size());
            halMbufFree(outMbuf);
        }
    }

    executor.Stop();
    executor.WaitForStop();
    executor.Destroy();
}

TEST_F(MultiFlowFuncSTest, register_multi_func_raw_data_test)
{
    std::vector<uint32_t> inputQueues;
    std::vector<uint32_t> outputQueues;
    std::string batchModelPath = CreateRawDataBatchModel(inputQueues, outputQueues);

    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    std::vector<int64_t> shape = {1, 2, 3, 4};
    std::vector<float> floatValue = {0, 1.1, 2.2, 3.3, 4.4};
    for (int64_t j = 0; j < UDF_ST_QUEUE_MAX_DEPTH; ++j) {
        for (size_t i = 0; i < inputQueues.size(); ++i) {
            DataEnqueue(inputQueues[i], shape, TensorDataType::DT_FLOAT, floatValue[i]);
        }
    }

    constexpr uint32_t maxWaitSecond = 2;
    for (int64_t j = 0; j < UDF_ST_QUEUE_MAX_DEPTH; ++j) {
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
            std::vector<float> expectOutput(CalcElementCnt(shape), floatValue[i]);
            CheckMbufData(outMbuf, expectOutput.data(), expectOutput.size());
            halMbufFree(outMbuf);
        }
    }

    executor.Stop();
    executor.WaitForStop();
    executor.Destroy();
}

TEST_F(MultiFlowFuncSTest, multi_func_with_invalid_inputMaps)
{
    int32_t multiFuncInNum = 4;
    int32_t multiFuncOutNum = 2;
    std::vector<uint32_t> multiInputQids(multiFuncInNum, 0);
    std::vector<uint32_t> multiOutputQids(multiFuncOutNum, 0);
    std::map<AscendString, ff::udf::AttrValue> attrs;
    std::string batchModelPath1 =
        CreateAbnormalBatchModel(multiInputQids, multiOutputQids, multiFuncInNum, multiFuncOutNum, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath1);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_NE(ret, FLOW_FUNC_SUCCESS);
    std::string batchModelPath2 =
        CreateAbnormalBatchModel(multiInputQids, multiOutputQids, multiFuncInNum - 1, multiFuncOutNum, attrs);
    batchModels = FlowFuncModel::ParseModels(batchModelPath2);
    EXPECT_EQ(batchModels.size(), 1);
    ret = executor.Init(batchModels);
    EXPECT_NE(ret, FLOW_FUNC_SUCCESS);
    executor.WaitForStop();
}

TEST_F(MultiFlowFuncSTest, multi_func_with_invalid_func_name)
{
    int32_t multiFuncInNum = 4;
    int32_t multiFuncOutNum = 2;
    std::vector<uint32_t> multiInputQids(multiFuncInNum, 0);
    std::vector<uint32_t> multiOutputQids(multiFuncOutNum, 0);
    std::map<AscendString, ff::udf::AttrValue> attrs;
    std::string batchModelPath1 =
        CreateInvalidFuncNameBatchModel(multiInputQids, multiOutputQids, multiFuncInNum, multiFuncOutNum, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath1);
    EXPECT_EQ(batchModels.size(), 1);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    MbufHeadMsg headMsg{0};
    std::vector<int64_t> shape = {1, 2};
    uint32_t inputValue[] = {11, 22};
    for (auto i = 0; i < multiFuncInNum; i++) {
        DataEnqueue(multiInputQids[i], shape, TensorDataType::DT_UINT32, headMsg, inputValue);
    }

    for (size_t i = 0; i < multiFuncOutNum; i++) {
        void *outMbufPtr = nullptr;
        constexpr uint32_t maxWaitSecond = 5;
        uint32_t waitSecond = 0;
        while (waitSecond < maxWaitSecond) {
            auto drvRet = halQueueDeQueue(0, multiOutputQids[i], &outMbufPtr);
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

    executor.Stop();
    executor.WaitForStop();
    executor.Destroy();
}

TEST_F(MultiFlowFuncSTest, multi_func_basic_test)
{
    int32_t multiFuncInNum = 4;
    int32_t multiFuncOutNum = 2;
    int32_t singleFuncInNum = 2;
    int32_t singleFuncOutNum = 1;
    std::vector<uint32_t> multiInputQids(multiFuncInNum, 0);
    std::vector<uint32_t> multiOutputQids(multiFuncOutNum, 0);
    std::vector<uint32_t> singleInputQids(singleFuncInNum, 0);
    std::vector<uint32_t> singleOutputQids(singleFuncOutNum, 0);
    std::map<AscendString, ff::udf::AttrValue> attrs;
    std::string batchModelPath =
        CreateBatchModel(multiInputQids, multiOutputQids, singleInputQids, singleOutputQids, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 2);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    MbufHeadMsg headMsg{0};
    std::vector<int64_t> shape = {1, 2};
    uint32_t inputValue[] = {11, 22};
    for (auto i = 0; i < multiFuncInNum; i++) {
        DataEnqueue(multiInputQids[i], shape, TensorDataType::DT_UINT32, headMsg, inputValue);
    }

    for (auto i = 0; i < singleFuncInNum; i++) {
        DataEnqueue(singleInputQids[i], shape, TensorDataType::DT_UINT32, headMsg, inputValue);
    }

    for (size_t i = 0; i < multiFuncOutNum; i++) {
        void *outMbufPtr = nullptr;
        constexpr uint32_t maxWaitSecond = 60;
        uint32_t waitSecond = 0;
        while (waitSecond < maxWaitSecond) {
            auto drvRet = halQueueDeQueue(0, multiOutputQids[i], &outMbufPtr);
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
            std::vector<uint32_t> expectOutput = {22, 44};
            CheckMbufData(outMbuf, shape, TensorDataType::DT_UINT32, expectOutput.data(), expectOutput.size());
        } else {
            std::vector<uint32_t> expectOutput = {33, 66};
            CheckMbufData(outMbuf, shape, TensorDataType::DT_UINT32, expectOutput.data(), expectOutput.size());
        }

        halMbufFree(outMbuf);
    }

    for (size_t i = 0; i < singleOutputQids.size(); i++) {
        void *outMbufPtr = nullptr;
        constexpr uint32_t maxWaitSecond = 60;
        uint32_t waitSecond = 0;
        while (waitSecond < maxWaitSecond) {
            auto drvRet = halQueueDeQueue(0, singleOutputQids[i], &outMbufPtr);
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
        std::vector<uint32_t> expectOutput = {22, 44};
        CheckMbufData(outMbuf, shape, TensorDataType::DT_UINT32, expectOutput.data(), expectOutput.size());
        halMbufFree(outMbuf);
    }

    executor.Stop();
    executor.WaitForStop();
    executor.Destroy();
}

TEST_F(MultiFlowFuncSTest, multi_func_raise_exception)
{
    int32_t multiFuncInNum = 4;
    int32_t multiFuncOutNum = 2;
    int32_t singleFuncInNum = 2;
    int32_t singleFuncOutNum = 1;
    std::vector<uint32_t> multiInputQids(multiFuncInNum, 0);
    std::vector<uint32_t> multiOutputQids(multiFuncOutNum, 0);
    std::vector<uint32_t> singleInputQids(singleFuncInNum, 0);
    std::vector<uint32_t> singleOutputQids(singleFuncOutNum, 0);
    std::vector<uint32_t> statusOutputQueues(1, 0);
    std::map<AscendString, ff::udf::AttrValue> attrs;
    std::string batchModelPath =
        CreateBatchModel(multiInputQids, multiOutputQids, singleInputQids, singleOutputQids, attrs,
                         false, true, statusOutputQueues, {});
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 2);
    for (auto &model : batchModels) {
    model->input_align_attrs_ = {.align_max_cache_num = 4, .align_timeout = -1, .drop_when_not_align = false};
    }
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    MbufHeadMsg headMsg{0};
    headMsg.trans_id = 1;
    std::vector<int64_t> shape = {1, 2};
    uint32_t inputValue[] = {11, 22};
    uint32_t inputValueToRaise[] = {1000, 1000};

    DataEnqueue(multiInputQids[0], shape, TensorDataType::DT_UINT32, headMsg, inputValueToRaise);
    DataEnqueue(multiInputQids[1], shape, TensorDataType::DT_UINT32, headMsg, inputValueToRaise);

    sleep(20);
    // enqueue message queue failed
    EXPECT_EQ(executor.running_, true);
    executor.Stop();
    executor.WaitForStop();
    executor.Destroy();
}

TEST_F(MultiFlowFuncSTest, full_to_not_full)
{
    int32_t multiFuncInNum = 4;
    int32_t multiFuncOutNum = 2;
    int32_t singleFuncInNum = 2;
    int32_t singleFuncOutNum = 1;
    std::vector<uint32_t> multiInputQids(multiFuncInNum, 0);
    std::vector<uint32_t> multiOutputQids(multiFuncOutNum, 0);
    std::vector<uint32_t> singleInputQids(singleFuncInNum, 0);
    std::vector<uint32_t> singleOutputQids(singleFuncOutNum, 0);
    std::map<AscendString, ff::udf::AttrValue> attrs;
    std::string batchModelPath =
        CreateBatchModel(multiInputQids, multiOutputQids, singleInputQids, singleOutputQids, attrs);
    auto batchModels = FlowFuncModel::ParseModels(batchModelPath);
    EXPECT_EQ(batchModels.size(), 2);
    FlowFuncExecutor executor;
    auto ret = executor.Init(batchModels);
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);
    ret = executor.Start();
    EXPECT_EQ(ret, FLOW_FUNC_SUCCESS);

    MbufHeadMsg headMsg{0};
    std::vector<int64_t> shape = {1, 2};
    uint32_t inputValue[] = {11, 22};
    for (int64_t i = 0; i < UDF_ST_QUEUE_MAX_DEPTH + 2; ++i) {
        for (auto j = 0; j < multiFuncInNum; j++) {
            DataEnqueue(multiInputQids[j], shape, TensorDataType::DT_UINT32, headMsg, inputValue);
        }
    }
    for (int64_t i = 0; i < UDF_ST_QUEUE_MAX_DEPTH + 2; ++i) {
        for (auto j = 0; j < singleFuncInNum; j++) {
            DataEnqueue(singleInputQids[j], shape, TensorDataType::DT_UINT32, headMsg, inputValue);
        }
    }

    sleep(1);
    for (int64_t i = 0; i < UDF_ST_QUEUE_MAX_DEPTH + 2; i++) {
        for (size_t j = 0; j < multiOutputQids.size(); j++) {
            void *outMbufPtr = nullptr;
            constexpr uint32_t maxWaitSecond = 120;
            uint32_t waitSecond = 0;
            while (waitSecond < maxWaitSecond) {
                auto drvRet = halQueueDeQueue(0, multiOutputQids[j], &outMbufPtr);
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
            if (j == 0) {
                std::vector<uint32_t> expectOutput = {22, 44};
                CheckMbufData(outMbuf, shape, TensorDataType::DT_UINT32, expectOutput.data(), expectOutput.size());
            } else {
                std::vector<uint32_t> expectOutput = {33, 66};
                CheckMbufData(outMbuf, shape, TensorDataType::DT_UINT32, expectOutput.data(), expectOutput.size());
            }
            halMbufFree(outMbuf);
        }
    }

    for (int64_t i = 0; i < UDF_ST_QUEUE_MAX_DEPTH + 2; i++) {
        for (size_t j = 0; j < singleOutputQids.size(); j++) {
            void *outMbufPtr = nullptr;
            constexpr uint32_t maxWaitSecond = 120;
            uint32_t waitSecond = 0;
            while (waitSecond < maxWaitSecond) {
                auto drvRet = halQueueDeQueue(0, singleOutputQids[j], &outMbufPtr);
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
            std::vector<uint32_t> expectOutput = {22, 44};
            CheckMbufData(outMbuf, shape, TensorDataType::DT_UINT32, expectOutput.data(), expectOutput.size());
            halMbufFree(outMbuf);
        }
    }

    executor.Stop();
    executor.WaitForStop();
    executor.Destroy();
}
}  // namespace FlowFunc
