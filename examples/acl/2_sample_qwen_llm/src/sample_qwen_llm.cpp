/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include "../../common/sampleDevice.h"
#include "../../common/sampleModel.h"
#include "../../common/utils.h"

using namespace std;
bool g_isDevice = false;

class SampleQwenLlm {
public:
    SampleQwenLlm() = default;
    ~SampleQwenLlm() = default;

    Result InitResource(const char *modelPath);
    Result Process();
    Result PrepareModel(const char *modelPath);
    void OutputModelResult();
private:
    // Device resource.
    std::shared_ptr<AclInstance> aclInstance_;
    std::shared_ptr<AclDevice> device_;
    std::shared_ptr<AclContext> context_;
    std::shared_ptr<AclStream> stream_;

    // Model.
    std::shared_ptr<AclModelWeight> modelWeight_;
    std::shared_ptr<AclModelWork> modelWork_;
    std::shared_ptr<AclModelDesc> modelDesc_;
    std::shared_ptr<AclLlmModelInput> modelInput_;
    std::shared_ptr<AclModelOutput> modelOutput_;
    uint32_t modelId_;
};

Result SampleQwenLlm::InitResource(const char *modelPath)
{
    // ACL init.
    aclInstance_ = std::make_shared<AclInstance>(modelPath);
    INFO_LOG("acl init success");

    // Set device.
    device_ = std::make_shared<AclDevice>(0);
    INFO_LOG("set device success");

    // Create context (set current).
    context_ = std::make_shared<AclContext>(0);
    INFO_LOG("create context success");

    // Create stream.
    stream_ = std::make_shared<AclStream>();
    INFO_LOG("create stream success");

    // Get run mode
    // runMode is ACL_HOST which represents app is running in host
    // runMode is ACL_DEVICE which represents app is running in device
    aclrtRunMode runMode;
    auto ret = aclrtGetRunMode(&runMode);
    if (ret != ACL_SUCCESS) {
        return FAILED;
    }
    g_isDevice = (runMode == ACL_DEVICE);
    return SUCCESS;
}

Result SampleQwenLlm::PrepareModel(const char *modelPath)
{
    // Load model.
    aclError ret = aclmdlLoadFromFile(modelPath, &modelId_);
    if (ret != ACL_SUCCESS) {
        return FAILED;
    }
    INFO_LOG("load model %s success.", modelPath);

    // Create ModelDesc.
    modelDesc_ = std::make_shared<AclModelDesc>(modelId_);

    return SUCCESS;
}

void SampleQwenLlm::OutputModelResult()
{
    for (size_t i = 0; i < aclmdlGetDatasetNumBuffers(modelOutput_->GetDataSet()); ++i) {
        // Get model output data
        aclDataBuffer* dataBuffer = aclmdlGetDatasetBuffer(modelOutput_->GetDataSet(), i);
        void* data = aclGetDataBufferAddr(dataBuffer);
        uint32_t len = aclGetDataBufferSizeV2(dataBuffer);

        void *outHostData = nullptr;
        aclError ret = ACL_SUCCESS;
        float *outData = nullptr;
        if (!g_isDevice) {
            aclError ret = aclrtMallocHost(&outHostData, len);
            if (ret != ACL_SUCCESS) {
                ERROR_LOG("aclrtMallocHost failed, malloc len[%u], errorCode[%d]",
                    len, static_cast<int32_t>(ret));
                return;
            }

            // If app is running in host, need copy model output data from device to host
            ret = aclrtMemcpy(outHostData, len, data, len, ACL_MEMCPY_DEVICE_TO_HOST);
            if (ret != ACL_SUCCESS) {
                ERROR_LOG("aclrtMemcpy failed, errorCode[%d]", static_cast<int32_t>(ret));
                (void)aclrtFreeHost(outHostData);
                return;
            }

            outData = reinterpret_cast<float*>(outHostData);
        } else {
            outData = reinterpret_cast<float*>(data);
        }
        map<float, unsigned int, greater<float> > resultMap;
        for (unsigned int j = 0; j < len / sizeof(float); ++j) {
            resultMap[*outData] = j;
            outData++;
        }

        int cnt = 0;
        for (auto it = resultMap.begin(); it != resultMap.end(); ++it) {
            // Print top 5
            if (++cnt > 5) {
                break;
            }

            INFO_LOG("top %d: index[%d] value[%lf]", cnt, it->second, it->first);
        }
        if (!g_isDevice) {
            ret = aclrtFreeHost(outHostData);
            if (ret != ACL_SUCCESS) {
                ERROR_LOG("aclrtFreeHost failed, errorCode[%d]", static_cast<int32_t>(ret));
                return;
            }
        }
    }

    INFO_LOG("output data success");
    return;
}

Result SampleQwenLlm::Process()
{
    INFO_LOG("Start to Process.");
    std::vector<int32_t> inputIds;
    // 填充一些示例 token IDs (实际应该从 tokenizer 获取)
    inputIds.push_back(100);  // 你好
    inputIds.push_back(200);  // 吗
    // 剩余填充 0 (padding token)
    while (inputIds.size() < 512) {
        inputIds.push_back(0);
    }

    int numLayers = 24;
    modelInput_ = std::make_shared<AclLlmModelInput>(inputIds, numLayers);
    modelOutput_ = std::make_shared<AclModelOutput>(modelDesc_->GetModelDesc());

    INFO_LOG("Start to execute model.");
    aclError ret = aclmdlExecute(modelId_, modelInput_->GetDataSet(), modelOutput_->GetDataSet());
    if (ret != SUCCESS) {
        return FAILED;
    }

    // 打印前几个输出以验证
    std::cout << "  前 5 个输出:" << std::endl;

    size_t outputNum = aclmdlGetNumOutputs(modelDesc_->GetModelDesc());
    for (size_t i = 0; i < outputNum && i < 5; ++i) {
        size_t outputSize = aclmdlGetOutputSizeByIndex(modelDesc_->GetModelDesc(), i);
        aclDataBuffer* outputDataBuffer = aclmdlGetDatasetBuffer(modelOutput_->GetDataSet(), i);

        void *outputBuffer = nullptr;
        if (outputDataBuffer != nullptr) {
            outputBuffer = aclGetDataBufferAddr(outputDataBuffer);
        }

        std::cout << "  [" << i << "] size: " << outputSize << " bytes";

        if (i == 0 && outputBuffer != nullptr) {
            // 获取 logits (使用 float 类型)
            size_t numElements = outputSize / sizeof(float);
            std::vector<float> logits(numElements);

            aclError copyRet = aclrtMemcpy(logits.data(), outputSize,
                                            outputBuffer, outputSize,
                                            ACL_MEMCPY_DEVICE_TO_HOST);

            if (copyRet == ACL_SUCCESS) {
                // 找到最大概率的 token
                size_t vocabSize = 151936;
                size_t seqLen = numElements / vocabSize;

                if (seqLen > 0) {
                    // 获取最后一个位置的 logits
                    size_t lastPos = seqLen - 1;
                    const float* lastLogits = logits.data() + lastPos * vocabSize;

                    // 找到最大值（简化版）
                    int maxIdx = 0;
                    float maxVal = lastLogits[0];
                    for (size_t j = 1; j < std::min(vocabSize, size_t(100)); ++j) {
                        float val = lastLogits[j];
                        if (val > maxVal) {
                            maxVal = val;
                            maxIdx = j;
                        }
                    }

                    std::cout << ", predicted_token_id: " << maxIdx;
                }
            } else {
                std::cout << ", copy 数据失败: " << copyRet;
            }
        }

        std::cout << std::endl;
    }
    return SUCCESS;
}

int main()
{
    INFO_LOG("SAMPLE start to execute.");

    // To better demonstrate the core usage of the acl interface, the sample encapsulates
    // the resource management within SampleQwenLlm, and the resource
    // release relies on the destructor of SampleQwenLlm. Therefore,
    // using curly braces to define the scope ensures that it is destructed and resources
    // are released before the process exits.
    {
        SampleQwenLlm sampleQwen;
        const char *aclConfigPath = "../src/acl.json";
        Result ret = sampleQwen.InitResource(aclConfigPath);
        if (ret != SUCCESS) {
            ERROR_LOG("SAMPLE NOT PASSED: sample init resource failed.");
            return FAILED;
        }

        ret = sampleQwen.PrepareModel("../model/qwen.om");
        if (ret != SUCCESS) {
            ERROR_LOG("SAMPLE NOT PASSED: sample prepare model failed.");
            return FAILED;
        }

        ret = sampleQwen.Process();
        if (ret != SUCCESS) {
            ERROR_LOG("SAMPLE NOT PASSED: sample process failed.");
            return FAILED;
        }
    }

    INFO_LOG("SAMPLE PASSED.");
    return SUCCESS;
}