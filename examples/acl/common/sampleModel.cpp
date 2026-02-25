/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sampleModel.h"
#include "utils.h"

aclmdlDataset *AclModelOutput::GetDataSet()
{
    return dataset_;
}

aclmdlDataset *AclModelInput::GetDataSet()
{
    return dataset_;
}

aclmdlDataset *AclLlmModelInput::GetDataSet()
{
    return dataset_;
}

size_t AclModelWork::GetModelWorkSize()
{
    return modelWorkSize_;
}

void *AclModelWork::GetModelWorkPtr()
{
    return modelWorkPtr_;
}

size_t AclModelWeight::GetModelWeightSize()
{
    return modelWeightSize_;
}

void *AclModelWeight::GetModelWeightPrt()
{
    return modelWeightPtr_;
}

aclmdlDesc *AclModelDesc::GetModelDesc()
{
    return modelDesc_;
}

AclModelInput::AclModelInput(void *inputDataBuffer, size_t bufferSize, aclmdlDesc *modelDesc)
{
    CHECK_NOT_NULL(modelDesc);
    uint32_t dataNum = aclmdlGetNumInputs(modelDesc);
    dataset_ = aclmdlCreateDataset();
    CHECK_NOT_NULL(dataset_);
    aclDataBuffer *inputData = aclCreateDataBuffer(inputDataBuffer, bufferSize);
    CHECK_NOT_NULL(inputData);
    CHECK(aclmdlAddDatasetBuffer(dataset_, inputData));

    size_t dynamicIdx = 0;
    auto ret = aclmdlGetInputIndexByName(modelDesc, ACL_DYNAMIC_TENSOR_NAME, &dynamicIdx);
    if ((ret == ACL_SUCCESS) && (dynamicIdx == (dataNum - 1))) {
        size_t dataLen = aclmdlGetInputSizeByIndex(modelDesc, dynamicIdx);
        void *data = nullptr;
        CHECK(aclrtMalloc(&data, dataLen, ACL_MEM_MALLOC_HUGE_FIRST));
        aclDataBuffer *dataBuf = aclCreateDataBuffer(data, dataLen);
        CHECK_NOT_NULL(dataBuf);
        CHECK(aclmdlAddDatasetBuffer(dataset_, dataBuf));
    }
}

AclModelInput::~AclModelInput()
{
    CHECK_NOT_NULL(dataset_);

    for (size_t i = 0; i < aclmdlGetDatasetNumBuffers(dataset_); ++i) {
        aclDataBuffer *dataBuffer = aclmdlGetDatasetBuffer(dataset_, i);
        CHECK(aclDestroyDataBuffer(dataBuffer));
    }
    CHECK(aclmdlDestroyDataset(dataset_));
    dataset_ = nullptr;
}

AclLlmModelInput::AclLlmModelInput(const std::vector<int32_t>& inputIds, int numLayers)
{
    size_t numBuffers = aclmdlGetDatasetNumBuffers(dataset_);
    for (size_t i = 0; i < numBuffers; ++i) {
        aclDataBuffer* buffer = aclmdlGetDatasetBuffer(dataset_, i);
        if (buffer != nullptr) {
            void* data = aclGetDataBufferAddr(buffer);
            if (data != nullptr) {
                aclrtFree(data);
            }
        }
    }
    aclmdlDestroyDataset(dataset_);
    dataset_ = aclmdlCreateDataset();
    CHECK_NOT_NULL(dataset_);

    // ========== 1. Prepare input_ids ==========
    // 模型期望的 input_ids 大小是 4096 bytes = 1024 * sizeof(int32)
    // 实际使用时只需要提供有效的 token 数量
    size_t expectedInputIdsSize = 4096;  // 从模型信息获取
    size_t inputIdsSize = inputIds.size() * sizeof(int32_t);

    void* inputIdsDevice = nullptr;
    CHECK(aclrtMalloc(&inputIdsDevice, expectedInputIdsSize, ACL_MEM_MALLOC_HUGE_FIRST));

    // 如果输入较小，需要填充
    if (inputIdsSize < expectedInputIdsSize) {
        // 分配并清零 (aclrtMemset 签名: void* devPtr, size_t maxCount, int32_t value, size_t count)
        CHECK(aclrtMemset(inputIdsDevice, expectedInputIdsSize, 0, expectedInputIdsSize));
        // 然后复制实际数据
        CHECK(aclrtMemcpy(inputIdsDevice, inputIdsSize,
                                inputIds.data(), inputIdsSize,
                                ACL_MEMCPY_HOST_TO_DEVICE));
    } else {
        CHECK(aclrtMemcpy(inputIdsDevice, inputIdsSize,
                                inputIds.data(), inputIdsSize,
                                ACL_MEMCPY_HOST_TO_DEVICE));
    }

    // 使用实际大小（或期望大小）
    size_t actualSize = std::max(inputIdsSize, expectedInputIdsSize);

    // 创建 aclDataBuffer 并添加到数据集
    aclDataBuffer* inputBuffer = aclCreateDataBuffer(inputIdsDevice, actualSize);
    CHECK_NOT_NULL(inputBuffer);
    CHECK(aclmdlAddDatasetBuffer(dataset_, inputBuffer));

    // ========== 2. 准备 past_key_values ==========
    // 模型需要 48 个 KV-Cache 输入 (24 层 × 2)
    // 即使是首次推理，也需要分配正确大小的缓冲区

    // 根据模型信息，每个 past_key_* 的 size 是 131072 bytes
    // 计算验证: 131072 bytes = 65536 float16
    //           65536 / (batch=1 * num_kv_heads=2 * head_dim=64) = seq_len=512
    // 数据类型应该是 float16 (2 bytes per element)
    size_t kvSingleTensorSize = 131072;  // 从模型信息获取的大小

    for (int layer = 0; layer < numLayers; ++layer) {
        // 每层有 key 和 value 两个张量
        void* keyDevice = nullptr;
        void* valueDevice = nullptr;

        CHECK(aclrtMalloc(&keyDevice, kvSingleTensorSize, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK(aclrtMalloc(&valueDevice, kvSingleTensorSize, ACL_MEM_MALLOC_HUGE_FIRST));

        // 清零（首次推理没有 past KV）
        CHECK(aclrtMemset(keyDevice, kvSingleTensorSize, 0, kvSingleTensorSize));
        CHECK(aclrtMemset(valueDevice, kvSingleTensorSize, 0, kvSingleTensorSize));

        // 创建 dataBuffer 并添加
        aclDataBuffer* keyBuffer = aclCreateDataBuffer(keyDevice, kvSingleTensorSize);
        aclDataBuffer* valueBuffer = aclCreateDataBuffer(valueDevice, kvSingleTensorSize);

        if (keyBuffer) {
            CHECK(aclmdlAddDatasetBuffer(dataset_, keyBuffer));
        }
        if (valueBuffer) {
            CHECK(aclmdlAddDatasetBuffer(dataset_, valueBuffer));
        }
    }
}

AclLlmModelInput::~AclLlmModelInput()
{
    CHECK_NOT_NULL(dataset_);

    for (size_t i = 0; i < aclmdlGetDatasetNumBuffers(dataset_); ++i) {
        aclDataBuffer *dataBuffer = aclmdlGetDatasetBuffer(dataset_, i);
        CHECK(aclDestroyDataBuffer(dataBuffer));
    }
    CHECK(aclmdlDestroyDataset(dataset_));
    dataset_ = nullptr;
}

AclModelOutput::AclModelOutput(aclmdlDesc *modelDesc)
{
    CHECK_NOT_NULL(modelDesc);

    dataset_ = aclmdlCreateDataset();
    CHECK_NOT_NULL(dataset_);

    size_t outputSize = aclmdlGetNumOutputs(modelDesc);
    for (size_t i = 0; i < outputSize; ++i) {
        size_t modelOutputSize = aclmdlGetOutputSizeByIndex(modelDesc, i);
        void *outputBuffer = nullptr;
        CHECK(aclrtMalloc(&outputBuffer, modelOutputSize, ACL_MEM_MALLOC_HUGE_FIRST));
        aclDataBuffer *outputData = aclCreateDataBuffer(outputBuffer, modelOutputSize);
        CHECK_NOT_NULL(outputData);
        CHECK(aclmdlAddDatasetBuffer(dataset_, outputData));
    }
}

AclModelOutput::~AclModelOutput()
{
    if (dataset_ == nullptr) {
        return;
    }
    for (size_t i = 0; i < aclmdlGetDatasetNumBuffers(dataset_); ++i) {
        aclDataBuffer *dataBuffer = aclmdlGetDatasetBuffer(dataset_, i);
        void *data = aclGetDataBufferAddr(dataBuffer);
        CHECK(aclrtFree(data));
        CHECK(aclDestroyDataBuffer(dataBuffer));
    }
    CHECK(aclmdlDestroyDataset(dataset_));
    dataset_ = nullptr;
}