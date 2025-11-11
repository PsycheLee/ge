/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.
 * Description:
 */

#include "flow_func/meta_flow_func.h"
#include "flow_func/flow_func_log.h"
#include "common/inner_error_codes.h"

namespace FlowFuncSt {
class FlowFuncStub : public FlowFunc::MetaFlowFunc {
public:
    FlowFuncStub() = default;

    ~FlowFuncStub() override = default;

    int32_t Init() override
    {
        auto getRet = context_->GetAttr("out_type", outDataType_);
        if (getRet != FlowFunc::FLOW_FUNC_SUCCESS) {
            return getRet;
        }
        // just support cast to float and int64
        if ((outDataType_ != FlowFunc::TensorDataType::DT_FLOAT) &&
            (outDataType_ != FlowFunc::TensorDataType::DT_INT64)) {
            FLOW_FUNC_RUN_LOG_ERROR("outDataType must is invalid.");
            return -1;
        }

        (void)context_->GetAttr("need_re_init_attr", needReInit_);
        (void)context_->GetAttr("_test_reshape", testReshape_);
        if (needReInit_ && initTimes_ == 0) {
            ++initTimes_;
            return FlowFunc::FLOW_FUNC_ERR_INIT_AGAIN;
        }
        FLOW_FUNC_RUN_LOG_INFO("init success, device id[%d].", context_->GetRunningDeviceId());
        return FlowFunc::FLOW_FUNC_SUCCESS;
    }

    template<typename srcT, typename dstT>
    void Cast(srcT *src, dstT *dst, size_t count)
    {
        for (size_t i = 0; i < count; ++i) {
            dst[i] = static_cast<dstT>(src[i]);
        }
    }

    template<typename T>
    void Cast(T *src, void *dst, size_t count)
    {
        if (outDataType_ == FlowFunc::TensorDataType::DT_FLOAT) {
            Cast(src, static_cast<float *>(dst), count);
        } else if (outDataType_ == FlowFunc::TensorDataType::DT_INT64) {
            Cast(src, static_cast<int64_t *>(dst), count);
        }
    }

    int32_t CheckUserData() {
        if (context_->GetUserData(nullptr, sizeof(int32_t)) == FlowFunc::FLOW_FUNC_SUCCESS) {
            return FlowFunc::FLOW_FUNC_FAILED;
        }
        int32_t userData = 1;
        if (context_->GetUserData(&userData, 0) == FlowFunc::FLOW_FUNC_SUCCESS) {
            return FlowFunc::FLOW_FUNC_FAILED;
        }
        if (context_->GetUserData(&userData, sizeof(int32_t), 64) == FlowFunc::FLOW_FUNC_SUCCESS) {
            return FlowFunc::FLOW_FUNC_FAILED;
        }
        return FlowFunc::FLOW_FUNC_SUCCESS;
    }

    int32_t Proc(const std::vector<std::shared_ptr<FlowFunc::FlowMsg>> &inputTensors) override
    {
        int32_t expCode = 0;
        uint64_t contextId = 0;
        if (context_->GetException(expCode, contextId)) {
            FLOW_FUNC_LOG_ERROR("Get exception expCode[%d] contextId[%lu].", expCode, contextId);
            return FlowFunc::FLOW_FUNC_SUCCESS;
        }
        // cast only have 1 input
        if (inputTensors.size() != 1) {
            FLOW_FUNC_LOG_ERROR("input tensor size is invalid, size=%zu.", inputTensors.size());
            return FlowFunc::FLOW_FUNC_ERR_PARAM_INVALID;
        }

        auto inputTensor = inputTensors[0];
        // invalid input, trans to output
        if (inputTensor->GetRetCode() != 0) {
            auto ret = context_->SetOutput(0, inputTensor);
            return ret;
        }
        auto tensor = inputTensor->GetTensor();
        auto inputDataType = tensor->GetDataType();
        // type same
        if (inputDataType == outDataType_) {
            auto ret = context_->SetOutput(0, inputTensor);
            return ret;
        }
        if (CheckUserData() != FlowFunc::FLOW_FUNC_SUCCESS) {
            FLOW_FUNC_LOG_ERROR("Failed to CheckUserData.");
            return FlowFunc::FLOW_FUNC_FAILED;
        }
        int32_t userData = 1;
        if (context_->GetUserData(&userData, sizeof(int32_t)) != FlowFunc::FLOW_FUNC_SUCCESS) {
            return FlowFunc::FLOW_FUNC_FAILED;
        }
        if (userData != 0) {
            return FlowFunc::FLOW_FUNC_FAILED;
        }
        auto &inputShape = tensor->GetShape();
        auto outputTensor = context_->AllocTensorMsgWithAlign(inputShape, outDataType_, 16);
        if (outputTensor != nullptr) {
            FLOW_FUNC_LOG_ERROR("AllocTensorMsg is expected failed.");
            return FlowFunc::FLOW_FUNC_FAILED;
        }
        outputTensor = context_->AllocTensorMsgWithAlign(inputShape, outDataType_, 65);
        if (outputTensor != nullptr) {
            FLOW_FUNC_LOG_ERROR("AllocTensorMsg is expected failed.");
            return FlowFunc::FLOW_FUNC_FAILED;
        }
         outputTensor = context_->AllocTensorMsgWithAlign(inputShape, outDataType_, 256);
        if (outputTensor == nullptr) {
            FLOW_FUNC_LOG_ERROR("AllocTensorMsg failed.");
            return FlowFunc::FLOW_FUNC_FAILED;
        }

        auto dataSize = tensor->GetDataSize();
        if (dataSize == 0) {
            FLOW_FUNC_LOG_WARN("tensor is 0, no need calc.");
            return context_->SetOutput(0, outputTensor);
        }
        auto inputData = tensor->GetData();
        auto outputData = outputTensor->GetTensor()->GetData();
        FLOW_FUNC_LOG_INFO("inputDataType=%d.", static_cast<int32_t>(inputDataType));
        switch (inputDataType) {
            case FlowFunc::TensorDataType::DT_FLOAT:
                Cast(static_cast<float *>(inputData), outputData, dataSize / sizeof(float));
                break;
            case FlowFunc::TensorDataType::DT_INT16:
                Cast(static_cast<int16_t *>(inputData), outputData, dataSize / sizeof(int16_t));
                break;
            case FlowFunc::TensorDataType::DT_UINT16:
                Cast(static_cast<uint16_t *>(inputData), outputData, dataSize / sizeof(uint16_t));
                break;
            case FlowFunc::TensorDataType::DT_UINT32:
                Cast(static_cast<uint32_t *>(inputData), outputData, dataSize / sizeof(uint32_t));
                break;
            case FlowFunc::TensorDataType::DT_INT8:
                Cast(static_cast<int8_t *>(inputData), outputData, dataSize / sizeof(int8_t));
                break;
            default:
                // not support
                outputTensor->SetRetCode(FlowFunc::FLOW_FUNC_FAILED);
                break;
        }
        if (testReshape_) {
            int64_t elementCnt = 1;
            for (int64_t dim : inputShape) {
                elementCnt *= dim;
            }
            int32_t ret = outputTensor->GetTensor()->Reshape({elementCnt, 2});
            if (ret == FlowFunc::FLOW_FUNC_SUCCESS) {
                FLOW_FUNC_LOG_ERROR("expect reshape failed, but success.");
                return FlowFunc::FLOW_FUNC_FAILED;
            }

            ret = outputTensor->GetTensor()->Reshape(
                {elementCnt, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                 1, 1});
            if (ret == FlowFunc::FLOW_FUNC_SUCCESS) {
                FLOW_FUNC_LOG_ERROR("expect reshape failed as over max dims, but success.");
                return FlowFunc::FLOW_FUNC_FAILED;
            }

            ret = outputTensor->GetTensor()->Reshape({elementCnt});
            if (ret != FlowFunc::FLOW_FUNC_SUCCESS) {
                FLOW_FUNC_LOG_ERROR("expect reshape success, but failed.");
                return FlowFunc::FLOW_FUNC_FAILED;
            }
        }
        FLOW_FUNC_LOG_DEBUG("proc end.");
        FlowFunc::OutOptions options;
        return context_->SetOutput(0, outputTensor, options);
    }

protected:
    bool needReInit_ = false;
    bool testReshape_ = false;
    uint32_t initTimes_ = 0;
    FlowFunc::TensorDataType outDataType_ = FlowFunc::TensorDataType::DT_FLOAT;
};

class FlowFuncStubWithDummyQ : public FlowFuncStub {
public:
    int32_t Proc(const std::vector<std::shared_ptr<FlowFunc::FlowMsg>> &inputTensors) override
    {
        // cast only have 1 input
        if (inputTensors.size() != 1) {
            FLOW_FUNC_LOG_ERROR("input tensor size is invalid, size=%zu.", inputTensors.size());
            return FlowFunc::FLOW_FUNC_ERR_PARAM_INVALID;
        }

        auto inputTensor = inputTensors[0];
        // invalid input, trans to output
        if (inputTensor->GetRetCode() != 0) {
            auto ret = context_->SetOutput(0, inputTensor);
            return ret;
        }
        auto tensor = inputTensor->GetTensor();
        auto inputDataType = tensor->GetDataType();
        // type same
        if (inputDataType == outDataType_) {
            auto ret = context_->SetOutput(0, inputTensor);
            context_->SetOutput(1, inputTensor);
            return ret;
        }
        if (CheckUserData() != FlowFunc::FLOW_FUNC_SUCCESS) {
            FLOW_FUNC_LOG_ERROR("Failed to CheckUserData.");
            return FlowFunc::FLOW_FUNC_FAILED;
        }
        int32_t userData = 1;
        if (context_->GetUserData(&userData, sizeof(int32_t)) != FlowFunc::FLOW_FUNC_SUCCESS) {
            return FlowFunc::FLOW_FUNC_FAILED;
        }
        if (userData != 0) {
            return FlowFunc::FLOW_FUNC_FAILED;
        }
        auto &inputShape = tensor->GetShape();
        auto outputTensor = context_->AllocTensorMsg(inputShape, outDataType_);
        if (outputTensor == nullptr) {
            FLOW_FUNC_LOG_ERROR("AllocTensorMsg failed.");
            return FlowFunc::FLOW_FUNC_FAILED;
        }

        auto dataSize = tensor->GetDataSize();
        if (dataSize == 0) {
            FLOW_FUNC_LOG_WARN("tensor is 0, no need calc.");
            return context_->SetOutput(0, outputTensor);
        }
        auto inputData = tensor->GetData();
        auto outputData = outputTensor->GetTensor()->GetData();
        FLOW_FUNC_LOG_INFO("inputDataType=%d.", static_cast<int32_t>(inputDataType));
        switch (inputDataType) {
            case FlowFunc::TensorDataType::DT_FLOAT:
                Cast(static_cast<float *>(inputData), outputData, dataSize / sizeof(float));
                break;
            case FlowFunc::TensorDataType::DT_INT16:
                Cast(static_cast<int16_t *>(inputData), outputData, dataSize / sizeof(int16_t));
                break;
            case FlowFunc::TensorDataType::DT_UINT16:
                Cast(static_cast<uint16_t *>(inputData), outputData, dataSize / sizeof(uint16_t));
                break;
            case FlowFunc::TensorDataType::DT_UINT32:
                Cast(static_cast<uint32_t *>(inputData), outputData, dataSize / sizeof(uint32_t));
                break;
            case FlowFunc::TensorDataType::DT_INT8:
                Cast(static_cast<int8_t *>(inputData), outputData, dataSize / sizeof(int8_t));
                break;
            default:
                // not support
                outputTensor->SetRetCode(FlowFunc::FLOW_FUNC_FAILED);
                break;
        }
        FLOW_FUNC_LOG_DEBUG("proc end.");
        FlowFunc::OutOptions options;
        context_->SetMultiOutputs(0, {outputTensor}, options);
        return context_->SetOutput(1, outputTensor);
    }
};
REGISTER_FLOW_FUNC("FlowFuncSt", FlowFuncStub);
REGISTER_FLOW_FUNC("FlowFuncStWithDummy", FlowFuncStubWithDummyQ);
}