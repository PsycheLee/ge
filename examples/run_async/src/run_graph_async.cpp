/**
* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <acl.h>
#include <acl_rt.h>
#include <sstream>
#include <unordered_map>
#include <chrono>
#include <atomic>
#include <iostream>
#include "model_inference.h"
#include "random_input_data_generator.h"
#include <mutex>
#include <condition_variable>

using namespace gerec;

void FreeHostTensors(const std::shared_ptr<std::vector<gert::Tensor>> &tensors) {
  for (auto &t : *tensors) {
    if (t.GetAddr()) aclrtFreeHost(t.GetAddr());
  }
}

// 构建DCN_v2.pb模型配置
ModelConfig BuildDCNV2Config(const std::string &model_path, const std::string &model_type) {
  std::vector<TensorSpec> inputs = {TensorSpec{"X", ge::DT_FLOAT, {{1,3,224,224}, {1,3,224,224}},
      {ge::FORMAT_ND, ge::FORMAT_ND, {}}}};
  std::vector<TensorSpec> outputs = {
      {"Gemm:0", ge::DT_FLOAT, {{1,1000}, {1,1000}}, {ge::FORMAT_ND, ge::FORMAT_ND, {}}}};

  // 构建DCN_v2模型解析参数
  int input_size = 1;
  std::map<ge::AscendString, ge::AscendString> parser = {};

  ModelConfig cfg;
  cfg.model_path = model_path;
  cfg.model_type = model_type;
  cfg.input_specs = std::move(inputs);
  cfg.output_specs = std::move(outputs);
  cfg.parser_params = std::move(parser);
  return cfg;
}

void PrintTensorData(const gert::Tensor &tensor) {
  const float *output_data = tensor.GetData();
  const output_size = tensor.GetSize();
  std::cout << "[";
  for (size_t i = 0UL; i < output_size / sizeof(float); i++) {
    std::cout << output_data[i];
    if (i < output_size / sizeof(float) - 1) {
      std::cout << ", ";
    }
    if (i % 50 == 0) {
      std::cout << std::endl;
    }
  }
  std::cout << "]" << std::endl;
}

ge::Status RunInference(const ModelConfig &cfg) {
  auto model_inference = gerec::ModelInference::Builder(cfg.model_path, cfg.model_type)
                         .GraphParserParams(cfg.parser_params)
                         .Build();
  // 初始化GE资源
  if (model_inference->Init() != ge::SUCCESS) {
    std::cerr << "Init ModelInference failed" << std::endl;
    return ge::FAILED;
  }
  // 编译模型
  if (model_inference->Compile() != SUCCESS) {
    std::cerr << "Compile Model failed" << std::endl;
    return ge::FAILED;
  }
  // 构造输入输出
  std::shared_ptr<std::vector<gert::Tensor>> all_inputs = nullptr;
  std::shared_ptr<std::vector<gert::Tensor>> all_outputs = nullptr;
  if (PrepareHostData(cfg, all_inputs, all_outputs) != ge::SUCCESS) {
    for (const auto &t : all_inputs) {
      FreeHostTensors(t);
    }
    for (const auto &t : all_outputs) {
      FreeHostTensors(t);
    }
    return ge::FAILED;
  }
  std::atomic<long long> total_exec_us{0};
  auto global_start = std::chrono::high_resolution_clock::now();
  // 异步回调函数
  std::mutex mutex;
  std::condition_variable cond;
  std::atomic<bool> run_async_done = false;
  auto callback = [&](std::shared_ptr<std::vector<gert::Tensor>> outputs,
                      std::shared_ptr<std::vector<gert::Tensor>> inputs, bool status) {
    FreeHostTensors(inputs);
    run_async_done = true;
    cond.notify_all();
  };
  // 编译执行
  if (model_inference->RunGraphAsync(all_inputs, all_outputs, callback) != ge::SUCCESS) {
    std::cerr << "Run Graph Async failed at " << i << std::endl;
    return ge::FAILED;
  }
  std::unique_lock<std::mutex> lock(mutex);
  cond.wait(lock, [&]() { return run_async_done.load(); });
  for (size_t i = 0UL; i < all_outputs.size(); i++) {
    std::cout << "Output tensor: " << i << ": " << std::endl;
    PrintTensor(all_outputs[i]);
  }
  FreeHostTensors(all_outputs);
  std::cout << "Run inferences success" << std::endl;
  return ge::SUCCESS;
}

int main(int argc, char *argv[]) {
  const std::string model_path = "./data/resnet50_Opset16.onnx";
  const std::string model_type = "Onnx";
  ModelConfig cfg = BuildDCNV2Config(model_path, model_type);
  ge::Status status = RunInference(cfg);
  if (status != ge::SUCCESS) {
    std::cerr << "RunInference failed" << std::endl;
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}