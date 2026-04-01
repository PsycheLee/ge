/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "acl/acl.h"

#define INFO_LOG(fmt, ...) fprintf(stdout, "[INFO]  " fmt "\n", ##__VA_ARGS__)
#define ERROR_LOG(fmt, ...) fprintf(stderr, "[ERROR] " fmt "\n", ##__VA_ARGS__)

namespace {
constexpr int32_t kDeviceId = 0;
constexpr float kEps = 1e-4F;
}

static void DestroyDataset(aclmdlDataset *dataset)
{
  if (dataset == nullptr) {
    return;
  }
  const size_t bufferNum = aclmdlGetDatasetNumBuffers(dataset);
  for (size_t i = 0; i < bufferNum; ++i) {
    aclDataBuffer *buffer = aclmdlGetDatasetBuffer(dataset, i);
    if (buffer == nullptr) {
      continue;
    }
    void *addr = aclGetDataBufferAddr(buffer);
    if (addr != nullptr) {
      (void)aclrtFree(addr);
    }
    (void)aclDestroyDataBuffer(buffer);
  }
  (void)aclmdlDestroyDataset(dataset);
}

int main(int argc, char *argv[])
{
  const char *modelPath = (argc > 1) ? argv[1] : "../output/single_add.om";
  const char *aclConfigPath = (argc > 2) ? argv[2] : "../src/acl.json";

  INFO_LOG("SAMPLE start to execute.");
  INFO_LOG("modelPath: %s", modelPath);
  INFO_LOG("aclConfigPath: %s", aclConfigPath);

  aclError ret = ACL_SUCCESS;
  bool aclInited = false;
  bool deviceSet = false;
  bool modelLoaded = false;

  aclrtContext context = nullptr;
  aclrtStream stream = nullptr;
  uint32_t modelId = 0;
  aclmdlDesc *modelDesc = nullptr;
  aclmdlDataset *inputDataset = nullptr;
  aclmdlDataset *outputDataset = nullptr;
  size_t inputSize = 0;
  size_t inputElementCount = 0;
  std::vector<float> inputHost;
  void *inputDev = nullptr;
  aclDataBuffer *inputBuffer = nullptr;
  size_t outputNum = 0;
  aclDataBuffer *output0 = nullptr;
  void *output0Dev = nullptr;
  size_t output0Bytes = 0;
  size_t outputElementCount = 0;
  std::vector<float> outputHost;
  size_t checkCount = 0;
  bool success = false;

  ret = aclInit(aclConfigPath);
  if (ret != ACL_SUCCESS) {
    ERROR_LOG("aclInit failed, errorCode[%d]", static_cast<int32_t>(ret));
    goto CLEANUP;
  }
  aclInited = true;

  ret = aclrtSetDevice(kDeviceId);
  if (ret != ACL_SUCCESS) {
    ERROR_LOG("aclrtSetDevice failed, errorCode[%d]", static_cast<int32_t>(ret));
    goto CLEANUP;
  }
  deviceSet = true;

  ret = aclrtCreateContext(&context, kDeviceId);
  if (ret != ACL_SUCCESS) {
    ERROR_LOG("aclrtCreateContext failed, errorCode[%d]", static_cast<int32_t>(ret));
    goto CLEANUP;
  }

  ret = aclrtCreateStream(&stream);
  if (ret != ACL_SUCCESS) {
    ERROR_LOG("aclrtCreateStream failed, errorCode[%d]", static_cast<int32_t>(ret));
    goto CLEANUP;
  }

  ret = aclmdlLoadFromFile(modelPath, &modelId);
  if (ret != ACL_SUCCESS) {
    ERROR_LOG("aclmdlLoadFromFile failed, errorCode[%d]", static_cast<int32_t>(ret));
    goto CLEANUP;
  }
  modelLoaded = true;

  modelDesc = aclmdlCreateDesc();
  if (modelDesc == nullptr) {
    ERROR_LOG("aclmdlCreateDesc failed.");
    goto CLEANUP;
  }
  ret = aclmdlGetDesc(modelDesc, modelId);
  if (ret != ACL_SUCCESS) {
    ERROR_LOG("aclmdlGetDesc failed, errorCode[%d]", static_cast<int32_t>(ret));
    goto CLEANUP;
  }

  inputSize = aclmdlGetInputSizeByIndex(modelDesc, 0);
  if (inputSize == 0 || (inputSize % sizeof(float)) != 0) {
    ERROR_LOG("invalid input size[%zu].", inputSize);
    goto CLEANUP;
  }
  inputElementCount = inputSize / sizeof(float);
  inputHost.resize(inputElementCount);
  for (size_t i = 0; i < inputElementCount; ++i) {
    inputHost[i] = static_cast<float>(i + 1U);
  }

  ret = aclrtMalloc(&inputDev, inputSize, ACL_MEM_MALLOC_HUGE_FIRST);
  if (ret != ACL_SUCCESS) {
    ERROR_LOG("aclrtMalloc input failed, errorCode[%d]", static_cast<int32_t>(ret));
    goto CLEANUP;
  }
  ret = aclrtMemcpy(inputDev, inputSize, inputHost.data(), inputSize, ACL_MEMCPY_HOST_TO_DEVICE);
  if (ret != ACL_SUCCESS) {
    ERROR_LOG("aclrtMemcpy input failed, errorCode[%d]", static_cast<int32_t>(ret));
    (void)aclrtFree(inputDev);
    goto CLEANUP;
  }

  inputDataset = aclmdlCreateDataset();
  if (inputDataset == nullptr) {
    ERROR_LOG("aclmdlCreateDataset input failed.");
    (void)aclrtFree(inputDev);
    goto CLEANUP;
  }
  inputBuffer = aclCreateDataBuffer(inputDev, inputSize);
  if (inputBuffer == nullptr) {
    ERROR_LOG("aclCreateDataBuffer input failed.");
    (void)aclrtFree(inputDev);
    goto CLEANUP;
  }
  ret = aclmdlAddDatasetBuffer(inputDataset, inputBuffer);
  if (ret != ACL_SUCCESS) {
    ERROR_LOG("aclmdlAddDatasetBuffer input failed, errorCode[%d]", static_cast<int32_t>(ret));
    (void)aclDestroyDataBuffer(inputBuffer);
    (void)aclrtFree(inputDev);
    goto CLEANUP;
  }

  outputDataset = aclmdlCreateDataset();
  if (outputDataset == nullptr) {
    ERROR_LOG("aclmdlCreateDataset output failed.");
    goto CLEANUP;
  }
  outputNum = aclmdlGetNumOutputs(modelDesc);
  for (size_t i = 0; i < outputNum; ++i) {
    const size_t outputSize = aclmdlGetOutputSizeByIndex(modelDesc, i);
    void *outputDev = nullptr;
    ret = aclrtMalloc(&outputDev, outputSize, ACL_MEM_MALLOC_HUGE_FIRST);
    if (ret != ACL_SUCCESS) {
      ERROR_LOG("aclrtMalloc output[%zu] failed, errorCode[%d]", i, static_cast<int32_t>(ret));
      goto CLEANUP;
    }

    aclDataBuffer *outputBuffer = aclCreateDataBuffer(outputDev, outputSize);
    if (outputBuffer == nullptr) {
      ERROR_LOG("aclCreateDataBuffer output[%zu] failed.", i);
      (void)aclrtFree(outputDev);
      goto CLEANUP;
    }

    ret = aclmdlAddDatasetBuffer(outputDataset, outputBuffer);
    if (ret != ACL_SUCCESS) {
      ERROR_LOG("aclmdlAddDatasetBuffer output[%zu] failed, errorCode[%d]", i, static_cast<int32_t>(ret));
      (void)aclDestroyDataBuffer(outputBuffer);
      (void)aclrtFree(outputDev);
      goto CLEANUP;
    }
  }

  ret = aclmdlExecute(modelId, inputDataset, outputDataset);
  if (ret != ACL_SUCCESS) {
    ERROR_LOG("aclmdlExecute failed, errorCode[%d]", static_cast<int32_t>(ret));
    goto CLEANUP;
  }

  output0 = aclmdlGetDatasetBuffer(outputDataset, 0);
  if (output0 == nullptr) {
    ERROR_LOG("get output0 failed.");
    goto CLEANUP;
  }
  output0Dev = aclGetDataBufferAddr(output0);
  output0Bytes = aclGetDataBufferSizeV2(output0);
  if (output0Dev == nullptr || output0Bytes == 0 || (output0Bytes % sizeof(float)) != 0) {
    ERROR_LOG("invalid output0 shape.");
    goto CLEANUP;
  }

  outputElementCount = output0Bytes / sizeof(float);
  outputHost.assign(outputElementCount, 0.0F);
  ret = aclrtMemcpy(outputHost.data(), output0Bytes, output0Dev, output0Bytes, ACL_MEMCPY_DEVICE_TO_HOST);
  if (ret != ACL_SUCCESS) {
    ERROR_LOG("aclrtMemcpy output failed, errorCode[%d]", static_cast<int32_t>(ret));
    goto CLEANUP;
  }

  checkCount = std::min(inputHost.size(), outputHost.size());
  for (size_t i = 0; i < checkCount; ++i) {
    const float expected = inputHost[i] * 2.0F;
    if (std::fabs(outputHost[i] - expected) > kEps) {
      ERROR_LOG("verify failed at index[%zu], expected[%f], actual[%f]", i, expected, outputHost[i]);
      goto CLEANUP;
    }
  }

  INFO_LOG("verify success, first 4 values: [%f, %f, %f, %f]",
           outputHost.size() > 0 ? outputHost[0] : 0.0F,
           outputHost.size() > 1 ? outputHost[1] : 0.0F,
           outputHost.size() > 2 ? outputHost[2] : 0.0F,
           outputHost.size() > 3 ? outputHost[3] : 0.0F);
  INFO_LOG("SAMPLE PASSED.");
  success = true;

CLEANUP:
  DestroyDataset(outputDataset);
  DestroyDataset(inputDataset);
  if (modelDesc != nullptr) {
    (void)aclmdlDestroyDesc(modelDesc);
    modelDesc = nullptr;
  }
  if (modelLoaded) {
    (void)aclmdlUnload(modelId);
  }
  if (stream != nullptr) {
    (void)aclrtDestroyStream(stream);
    stream = nullptr;
  }
  if (context != nullptr) {
    (void)aclrtDestroyContext(context);
    context = nullptr;
  }
  if (deviceSet) {
    (void)aclrtResetDevice(kDeviceId);
  }
  if (aclInited) {
    (void)aclFinalize();
  }

  if (!success) {
    ERROR_LOG("SAMPLE NOT PASSED.");
  }
  return success ? 0 : 1;
}
