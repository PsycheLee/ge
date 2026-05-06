/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdio>
#include <iostream>
#include <vector>

#include "acl/acl.h"

#define INFO_LOG(fmt, ...) printf("[INFO] " fmt "\n", ##__VA_ARGS__)
#define ERROR_LOG(fmt, ...) printf("[ERROR] " fmt "\n", ##__VA_ARGS__)

namespace {
bool CheckAcl(aclError ret, const char *expr) {
  if (ret == ACL_SUCCESS) {
    return true;
  }
  ERROR_LOG("%s failed, error code: %d", expr, ret);
  return false;
}

void PrintDims(const aclmdlIODims &dims) {
  std::cout << "[INFO] current output dims: [";
  for (size_t i = 0U; i < dims.dimCount; ++i) {
    if (i != 0U) {
      std::cout << ", ";
    }
    std::cout << dims.dims[i];
  }
  std::cout << "]" << std::endl;
}
}  // namespace

int main(int argc, char *argv[]) {
  if (argc != 2) {
    ERROR_LOG("Usage: %s <model_path>", argv[0]);
    return 1;
  }

  const char *model_path = argv[1];
  int32_t device_id = 0;
  uint32_t model_id = 0U;
  aclmdlDesc *model_desc = nullptr;
  aclmdlDataset *input_dataset = nullptr;
  aclmdlDataset *output_dataset = nullptr;
  void *input_dev = nullptr;
  void *output_dev = nullptr;
  aclDataBuffer *input_buffer = nullptr;
  aclDataBuffer *output_buffer = nullptr;

  if (!CheckAcl(aclInit(nullptr), "aclInit") || !CheckAcl(aclrtSetDevice(device_id), "aclrtSetDevice") ||
      !CheckAcl(aclmdlLoadFromFile(model_path, &model_id), "aclmdlLoadFromFile")) {
    return 1;
  }

  model_desc = aclmdlCreateDesc();
  if ((model_desc == nullptr) || !CheckAcl(aclmdlGetDesc(model_desc, model_id), "aclmdlGetDesc")) {
    return 1;
  }

  const size_t input_size = aclmdlGetInputSizeByIndex(model_desc, 0U);
  const size_t output_size = aclmdlGetOutputSizeByIndex(model_desc, 0U);
  std::vector<uint8_t> host_input = {1U, 0U, 1U, 0U, 1U, 0U, 0U, 1U};
  if (input_size != host_input.size()) {
    ERROR_LOG("unexpected input size: %zu, expected: %zu", input_size, host_input.size());
    return 1;
  }

  input_dataset = aclmdlCreateDataset();
  output_dataset = aclmdlCreateDataset();
  if ((input_dataset == nullptr) || (output_dataset == nullptr)) {
    ERROR_LOG("aclmdlCreateDataset failed");
    return 1;
  }

  if (!CheckAcl(aclrtMalloc(&input_dev, input_size, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc input") ||
      !CheckAcl(aclrtMalloc(&output_dev, output_size, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc output") ||
      !CheckAcl(aclrtMemcpy(input_dev, input_size, host_input.data(), input_size, ACL_MEMCPY_HOST_TO_DEVICE),
                "aclrtMemcpy input")) {
    return 1;
  }

  input_buffer = aclCreateDataBuffer(input_dev, input_size);
  output_buffer = aclCreateDataBuffer(output_dev, output_size);
  if ((input_buffer == nullptr) || (output_buffer == nullptr) ||
      !CheckAcl(aclmdlAddDatasetBuffer(input_dataset, input_buffer), "aclmdlAddDatasetBuffer input") ||
      !CheckAcl(aclmdlAddDatasetBuffer(output_dataset, output_buffer), "aclmdlAddDatasetBuffer output")) {
    return 1;
  }

  if (!CheckAcl(aclmdlExecute(model_id, input_dataset, output_dataset), "aclmdlExecute")) {
    return 1;
  }
  INFO_LOG("Model executed successfully.");

  aclmdlIODims current_dims {};
  if (CheckAcl(aclmdlGetCurOutputDims(model_desc, 0U, &current_dims), "aclmdlGetCurOutputDims")) {
    PrintDims(current_dims);
  }

  std::vector<int64_t> host_output(output_size / sizeof(int64_t), 0);
  if (!CheckAcl(aclrtMemcpy(host_output.data(), output_size, output_dev, output_size, ACL_MEMCPY_DEVICE_TO_HOST),
                "aclrtMemcpy output")) {
    return 1;
  }
  std::cout << "[INFO] output values:";
  for (size_t i = 0U; i < host_output.size(); ++i) {
    std::cout << " " << host_output[i];
  }
  std::cout << std::endl;

  if (input_buffer != nullptr) {
    (void)aclDestroyDataBuffer(input_buffer);
  }
  if (output_buffer != nullptr) {
    (void)aclDestroyDataBuffer(output_buffer);
  }
  if (input_dataset != nullptr) {
    (void)aclmdlDestroyDataset(input_dataset);
  }
  if (output_dataset != nullptr) {
    (void)aclmdlDestroyDataset(output_dataset);
  }
  if (input_dev != nullptr) {
    (void)aclrtFree(input_dev);
  }
  if (output_dev != nullptr) {
    (void)aclrtFree(output_dev);
  }
  if (model_desc != nullptr) {
    (void)aclmdlDestroyDesc(model_desc);
  }
  (void)aclmdlUnload(model_id);
  (void)aclrtResetDevice(device_id);
  (void)aclFinalize();
  return 0;
}
