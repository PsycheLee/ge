/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include "flow_func/meta_multi_func.h"
#include "flow_func/flow_func_log.h"
#include "flow_func/mbuf_flow_msg_queue.h"
#include "flow_func/mbuf_flow_msg.h"
#include <mutex>
#include "common/inner_error_codes.h"
namespace FlowFunc {
class MultiFlowFuncStub : public MetaMultiFunc {
public:
    MultiFlowFuncStub() = default;
    ~MultiFlowFuncStub() override = default;

    int32_t Init(const std::shared_ptr<MetaParams> &params) override
    {
        auto getRet = params->GetAttr("out_type", outDataType_);
        if (getRet != FLOW_FUNC_SUCCESS) {
            FLOW_FUNC_RUN_LOG_ERROR("GetAttr dType not exist.");
            return getRet;
        }
        if (outDataType_ != TensorDataType::DT_UINT32) {
            return -1;
        }
        AscendString attrVal;
        (void)params->GetAttr("need_re_init_attr", attrVal);
        needReInit_ = (attrVal == "true");
        if (needReInit_ && initTimes_ == 0) {
            ++initTimes_;
            return FLOW_FUNC_ERR_INIT_AGAIN;
        }
        return 0;
    }
    // a + b
    void Add(uint32_t *src1, uint32_t *src2, uint32_t *dst, size_t count)
    {
        for (size_t i = 0; i < count; ++i) {
            dst[i] = src1[i] + src2[i];
            FLOW_FUNC_LOG_DEBUG("input1 = %u, input2 = %u, sum = %u", src1[i], src2[i], dst[i]);
        }
    }
    // 2a + b
    void Add2(uint32_t *src1, uint32_t *src2, uint32_t *dst, size_t count)
    {
        for (size_t i = 0; i < count; ++i) {
            dst[i] = 2 * src1[i] + src2[i];
            FLOW_FUNC_LOG_DEBUG("input1 = %u, input2 = %u, sum = %u", src1[i], src2[i], dst[i]);
        }
    }

    int32_t Proc1(
        const std::shared_ptr<MetaRunContext> &runContext, const std::vector<std::shared_ptr<FlowMsg>> &inputFlowMsgs)
    {
        int32_t expCode = 0;
        uint64_t contextId = 0;
        if (runContext->GetException(expCode, contextId)) {
            FLOW_FUNC_LOG_ERROR("Get exception expCode[%d] contextId[%lu].", expCode, contextId);
            return FLOW_FUNC_FAILED;
        }
        if (inputFlowMsgs.size() != 2) {
            FLOW_FUNC_LOG_ERROR("add must have 2 input\n");
            return -1;
        }
        auto inputTensor1 = inputFlowMsgs[0]->GetTensor();
        auto inputTensor2 = inputFlowMsgs[1]->GetTensor();

        auto &inputShape1 = inputTensor1->GetShape();
        auto inputData1 = inputTensor1->GetData();
        auto inputData2 = inputTensor2->GetData();
        auto dataSize1 = inputTensor1->GetDataSize();
        if (((*static_cast<uint32_t *>(inputData1)) == 1000) && ((*static_cast<uint32_t *>(inputData2)) == 1000)) {
            FLOW_FUNC_LOG_INFO("Start raise exception");
            runContext->RaiseException(-100, 100);
            return FLOW_FUNC_SUCCESS;
        }
        // multi proc share init para from Init
        auto output = runContext->AllocTensorMsgWithAlign(inputShape1, outDataType_, 256);
        auto outputTensor = output->GetTensor();
        auto outputData = outputTensor->GetData();
        Add(static_cast<uint32_t *>(inputData1),
            static_cast<uint32_t *>(inputData2),
            static_cast<uint32_t *>(outputData),
            dataSize1 / sizeof(uint32_t));
        runContext->SetOutput(0, output);
        std::unique_lock<std::mutex> lock(countMutex_);
        setOutputCount_++;
        FLOW_FUNC_LOG_INFO("Proc1 enter, total proc count is %u", setOutputCount_);
        return FLOW_FUNC_SUCCESS;
    }

    int32_t Proc2(
        const std::shared_ptr<MetaRunContext> &runContext, const std::vector<std::shared_ptr<FlowMsg>> &inputFlowMsgs)
    {
        if (inputFlowMsgs.size() != 2) {
            FLOW_FUNC_LOG_ERROR("add must have 2 input\n");
            return -1;
        }
        auto inputTensor1 = inputFlowMsgs[0]->GetTensor();
        auto inputTensor2 = inputFlowMsgs[1]->GetTensor();

        auto &inputShape1 = inputTensor1->GetShape();
        auto inputData1 = inputTensor1->GetData();
        auto inputData2 = inputTensor2->GetData();
        auto dataSize1 = inputTensor1->GetDataSize();
        auto output = runContext->AllocTensorMsg(inputShape1, outDataType_);
        auto outputTensor = output->GetTensor();
        auto outputData = outputTensor->GetData();
        Add2(static_cast<uint32_t *>(inputData1),
            static_cast<uint32_t *>(inputData2),
            static_cast<uint32_t *>(outputData),
            dataSize1 / sizeof(uint32_t));
        runContext->SetOutput(1, output);
        std::unique_lock<std::mutex> lock(countMutex_);
        setOutputCount_++;
        FLOW_FUNC_LOG_INFO("Proc2 enter, total proc count is %u\n", setOutputCount_);
        return FLOW_FUNC_SUCCESS;
    }

private:
    TensorDataType outDataType_;
    std::mutex countMutex_;
    uint32_t setOutputCount_;
    bool needReInit_ = false;
    uint32_t initTimes_ = 0;
};

class MultiFlowFuncWithOneProcStub : public MetaMultiFunc {
public:
    MultiFlowFuncWithOneProcStub() = default;
    ~MultiFlowFuncWithOneProcStub() override = default;

    int32_t Init(const std::shared_ptr<MetaParams> &params) override
    {
        auto getRet = params->GetAttr("out_type", outDataType_);
        if (getRet != FLOW_FUNC_SUCCESS) {
            FLOW_FUNC_RUN_LOG_ERROR("GetAttr dType not exist.");
            return getRet;
        }
        if (outDataType_ != TensorDataType::DT_UINT32) {
            return -1;
        }
        (void)params->GetAttr("need_re_init_attr", needReInit_);
        if (needReInit_ && initTimes_ == 0) {
            ++initTimes_;
            return FLOW_FUNC_ERR_INIT_AGAIN;
        }
        return 0;
    }

    void Add(uint32_t *src1, uint32_t *src2, uint32_t *dst, size_t count)
    {
        for (size_t i = 0; i < count; ++i) {
            dst[i] = src1[i] + src2[i];
        }
    }

    int32_t SingleProc(
        const std::shared_ptr<MetaRunContext> &runContext, const std::vector<std::shared_ptr<FlowMsg>> &inputFlowMsgs)
    {
        if (inputFlowMsgs.size() != 2) {
            FLOW_FUNC_LOG_ERROR("add must have 2 input!!!");
            return -1;
        }
        auto inputTensor1 = inputFlowMsgs[0]->GetTensor();
        auto inputTensor2 = inputFlowMsgs[1]->GetTensor();

        auto &inputShape1 = inputTensor1->GetShape();
        auto inputData1 = inputTensor1->GetData();
        auto inputData2 = inputTensor2->GetData();
        auto dataSize1 = inputTensor1->GetDataSize();
        auto output = runContext->AllocTensorMsg(inputShape1, outDataType_);
        auto outputTensor = output->GetTensor();
        auto outputData = outputTensor->GetData();
        Add(static_cast<uint32_t *>(inputData1),
            static_cast<uint32_t *>(inputData2),
            static_cast<uint32_t *>(outputData),
            dataSize1 / sizeof(uint32_t));
        runContext->SetOutput(0, output);
        return FLOW_FUNC_SUCCESS;
    }

private:
    TensorDataType outDataType_;
    bool needReInit_ = false;
    uint32_t initTimes_ = 0;
};

class MultiFlowFuncWithStreamInputStub : public MetaMultiFunc {
public:
    MultiFlowFuncWithStreamInputStub() = default;
    ~MultiFlowFuncWithStreamInputStub() override = default;

    int32_t Init(const std::shared_ptr<MetaParams> &params) override
    {
        auto getRet = params->GetAttr("out_type", outDataType_);
        if (getRet != FLOW_FUNC_SUCCESS) {
            FLOW_FUNC_RUN_LOG_ERROR("GetAttr dType not exist.");
            return getRet;
        }
        if (outDataType_ != TensorDataType::DT_UINT32) {
            return -1;
        }
        (void)params->GetAttr("need_re_init_attr", needReInit_);
        if (needReInit_ && initTimes_ == 0) {
            ++initTimes_;
            return FLOW_FUNC_ERR_INIT_AGAIN;
        }
        return 0;
    }

    void Add(uint32_t *src1, uint32_t *src2, uint32_t *dst, size_t count)
    {
        for (size_t i = 0; i < count; ++i) {
            dst[i] = src1[i] + src2[i];
        }
    }

    int32_t StreamInputProc(
        const std::shared_ptr<MetaRunContext> &runContext, const std::vector<std::shared_ptr<FlowMsgQueue>> &inputMsgQueues)
    {
        if (inputMsgQueues.size() != 2) {
            FLOW_FUNC_LOG_ERROR("add must have 2 input\n");
            return -1;
        }
        std::shared_ptr<FlowMsg> inputFlowMsg1;
        std::shared_ptr<FlowMsg> inputFlowMsg2;
        auto ret1 = inputMsgQueues[0]->Dequeue(inputFlowMsg1, -1);
        auto ret2 = inputMsgQueues[1]->Dequeue(inputFlowMsg2, -1);
        if ((ret1 != FLOW_FUNC_SUCCESS) || (ret2 != FLOW_FUNC_SUCCESS)) {
            return FLOW_FUNC_FAILED;
        }

        auto inputTensor1 = std::dynamic_pointer_cast<MbufFlowMsg>(inputFlowMsg1)->GetTensor();
        auto inputTensor2 = std::dynamic_pointer_cast<MbufFlowMsg>(inputFlowMsg2)->GetTensor();

        auto &inputShape1 = inputTensor1->GetShape();
        auto inputData1 = inputTensor1->GetData();
        auto inputData2 = inputTensor2->GetData();
        auto dataSize1 = inputTensor1->GetDataSize();
        auto output = runContext->AllocTensorMsg(inputShape1, outDataType_);
        auto outputTensor = output->GetTensor();
        auto outputData = outputTensor->GetData();
        Add(static_cast<uint32_t *>(inputData1),
            static_cast<uint32_t *>(inputData2),
            static_cast<uint32_t *>(outputData),
            dataSize1 / sizeof(uint32_t));
        runContext->SetOutput(0, output);
        return FLOW_FUNC_SUCCESS;
    }

private:
    TensorDataType outDataType_;
    bool needReInit_ = false;
    uint32_t initTimes_ = 0;
};

class MultiFlowFuncWithCallNnStub : public MetaMultiFunc {
public:
    MultiFlowFuncWithCallNnStub() = default;
    ~MultiFlowFuncWithCallNnStub() override = default;
    int32_t CallNnProc1(
        const std::shared_ptr<MetaRunContext> &runContext, const std::vector<std::shared_ptr<FlowMsg>> &inputTensors)
    {
        if (inputTensors.size() != 2) {
            FLOW_FUNC_LOG_ERROR("input num size=%zu must be 2.", inputTensors.size());
            return FLOW_FUNC_ERR_PARAM_INVALID;
        }
        auto tensor = inputTensors[0]->GetTensor();
        if (tensor == nullptr) {
            FLOW_FUNC_LOG_ERROR("input[0]'s tensor is null.");
            return FLOW_FUNC_ERR_PARAM_INVALID;
        }
        int32_t ret = FLOW_FUNC_SUCCESS;
        std::vector<std::shared_ptr<FlowMsg>> outputMsgs;
        if (tensor->GetDataType() == FlowFunc::TensorDataType::DT_FLOAT) {
            ret = runContext->RunFlowModel("float_model_key", inputTensors, outputMsgs, 1000);
        } else {
            ret = runContext->RunFlowModel("other_model_key", inputTensors, outputMsgs, 1000);
        }

        if (ret != FLOW_FUNC_SUCCESS) {
            FLOW_FUNC_LOG_ERROR("run flow model failed, ret=%d.", ret);
            return ret;
        }

        for (size_t i = 0; i < outputMsgs.size(); ++i) {
            ret = runContext->SetOutput(i, outputMsgs[i]);
            if (ret != FLOW_FUNC_SUCCESS) {
                FLOW_FUNC_LOG_ERROR("set output failed, output idx=%zu.", i);
                return ret;
            }
            FLOW_FUNC_LOG_INFO("MultiFlowFuncWithCallNnStub:CallNnProc1 SetOutput[%zu] success.", i);
        }
        return FLOW_FUNC_SUCCESS;
    }

    int32_t CallNnProc2(
        const std::shared_ptr<MetaRunContext> &runContext, const std::vector<std::shared_ptr<FlowMsg>> &inputTensors)
    {
        if (inputTensors.size() != 2) {
            FLOW_FUNC_LOG_ERROR("input num size=%zu must be 2.", inputTensors.size());
            return FLOW_FUNC_ERR_PARAM_INVALID;
        }
        auto tensor = inputTensors[0]->GetTensor();
        if (tensor == nullptr) {
            FLOW_FUNC_LOG_ERROR("input[0]'s tensor is null.");
            return FLOW_FUNC_ERR_PARAM_INVALID;
        }
        int32_t ret = FLOW_FUNC_SUCCESS;
        std::vector<std::shared_ptr<FlowMsg>> outputMsgs;
        if (tensor->GetDataType() == FlowFunc::TensorDataType::DT_FLOAT) {
            ret = runContext->RunFlowModel("float_model_key", inputTensors, outputMsgs, 1000);
        } else {
            ret = runContext->RunFlowModel("other_model_key", inputTensors, outputMsgs, 1000);
        }

        if (ret != FLOW_FUNC_SUCCESS) {
            FLOW_FUNC_LOG_ERROR("run flow model failed, ret=%d.", ret);
            // must return error, test case depend this.
            return ret;
        }

        for (size_t i = 0; i < outputMsgs.size(); ++i) {
            ret = runContext->SetOutput(i, outputMsgs[i]);
            if (ret != FLOW_FUNC_SUCCESS) {
                FLOW_FUNC_LOG_ERROR("set output failed, output idx=%zu.", i);
                return ret;
            }
            FLOW_FUNC_LOG_INFO("MultiFlowFuncWithCallNnStub:CallNnProc2 SetOutput[%zu] success.", i);
        }
        return FLOW_FUNC_SUCCESS;
    }
};

class MultiFlowFuncWithRawDataStub : public MetaMultiFunc {
public:
    MultiFlowFuncWithRawDataStub() = default;
    ~MultiFlowFuncWithRawDataStub() override = default;

    int32_t RawDataProc(
        const std::shared_ptr<MetaRunContext> &runContext, const std::vector<std::shared_ptr<FlowMsg>> &inputFlowMsgs)
    {
        if (inputFlowMsgs.size() != 2) {
            FLOW_FUNC_LOG_ERROR("add must have 2 input!!!");
            return -1;
        }
        auto inputTensor0 = inputFlowMsgs[0]->GetTensor();
        auto inputTensor1 = inputFlowMsgs[1]->GetTensor();

        auto out0 = FlowBufferFactory::AllocTensor(inputTensor0->GetShape(), inputTensor0->GetDataType());
        auto outData0 = reinterpret_cast<float *>(out0->GetData());
        auto inputData0 = reinterpret_cast<float *>(inputTensor0->GetData());
        for (int64_t i = 0; i <  inputTensor0->GetElementCnt(); ++i) {
            outData0[i] = inputData0[i];
        }
        auto outMsg0 = runContext->ToFlowMsg(out0);
        runContext->SetOutput(0, outMsg0);

        auto inputSize1 = inputTensor1->GetDataSize();
        auto outMsg1 = runContext->AllocRawDataMsg(inputSize1);
        void *dataPtr1 = nullptr;
        uint64_t dataSize1 = 0UL;
        outMsg1->GetRawData(dataPtr1, dataSize1);
        for (uint64_t i = 0; i <  inputSize1; ++i) {
            reinterpret_cast<uint8_t *>(dataPtr1)[i] = reinterpret_cast<uint8_t *>(inputTensor1->GetData())[i];
        }
        runContext->SetOutput(1, outMsg1);
        return FLOW_FUNC_SUCCESS;
    }
};

FLOW_FUNC_REGISTRAR(MultiFlowFuncStub)
    .RegProcFunc("Proc1", &MultiFlowFuncStub::Proc1)
    .RegProcFunc("Proc2", &MultiFlowFuncStub::Proc2);

FLOW_FUNC_REGISTRAR(MultiFlowFuncWithOneProcStub).RegProcFunc("SingleProc", &MultiFlowFuncWithOneProcStub::SingleProc);
FLOW_FUNC_REGISTRAR(MultiFlowFuncWithStreamInputStub)
    .RegProcFunc("StreamInputProc", &MultiFlowFuncWithStreamInputStub::StreamInputProc);
FLOW_FUNC_REGISTRAR(MultiFlowFuncWithCallNnStub)
    .RegProcFunc("CallNnProc1", &MultiFlowFuncWithCallNnStub::CallNnProc1)
    .RegProcFunc("CallNnProc2", &MultiFlowFuncWithCallNnStub::CallNnProc2);
FLOW_FUNC_REGISTRAR(MultiFlowFuncWithRawDataStub)
    .RegProcFunc("RawDataProc", &MultiFlowFuncWithRawDataStub::RawDataProc);
}  // namespace FlowFunc