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
#include "random_input_data_generator.h"
#include "args_parser.h"

using namespace gerec;

void FreeHostTensors(const std::shared_ptr<std::vector<gert::Tensor>> &tensors) {
  for (auto &t : *tensors) {
    if (t.GetAddr()) aclrtFreeHost(t.GetAddr());
  }
}

// 构建DCN_v2.pb模型配置
ModelConfig BuildModelConfig(const Args &args) {
  std::vector<TensorSpec> inputs;
  for (size_t i = 0UL; i < args.input_shapes.size(); i++) {
    const std::string input_name = "Input_" + std::to_string(i);
    inputs.emplace_back(TensorSpec{input_name, ge::DT_FLOAT, args.input_shapes[i],
        {ge::FORMAT_ND, ge::FORMAT_ND, {}}});
  }
  std::vector<TensorSpec> outputs;
  for (size_t i = 0UL; i < args.output_shapes.size(); i++) {
    const std::string output_name = "Output_" + std::to_string(i);
    outputs.emplace_back(TensorSpec{output_name, ge::DT_FLOAT, args.output_shapes[i],
        {ge::FORMAT_ND, ge::FORMAT_ND, {}}});
  }
  // 构建模型解析参数, 当前默认为空
  std::map<ge::AscendString, ge::AscendString> parser = {};
  ModelConfig cfg;
  cfg.model_path = args.model_path;
  cfg.model_type = static_cast<ModelType>(args.model_type);
  cfg.input_specs = std::move(inputs);
  cfg.output_specs = std::move(outputs);
  cfg.parser_params = std::move(parser);
  return cfg;
}

void PrintTensorData(gert::Tensor &tensor) {
  // 当前写死的float类型，如果模型有变更这里可能要修改
  float *output_data = tensor.GetData();
  const size_t output_size = tensor.GetSize();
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

ge::Status RunInference() {
  ModelInference model_inference(cfg);
  // 初始化GE资源
  uint64_t device_id = 0;
  if (model_inference->Init() != ge::SUCCESS) {
    std::cerr << "Init ModelInference failed" << std::endl;
    return ge::FAILED;
  }
  // 编译模型
  if (model_inference->Compile() != SUCCESS) {
    std::cerr << "Compile Model failed" << std::endl;
    return ge::FAILED;
  }
  // 构造host输入输出
  std::shared_ptr<std::vector<gert::Tensor>> all_inputs = nullptr;
  std::shared_ptr<std::vector<gert::Tensor>> all_outputs = nullptr;
  if (PrepareHostData(cfg, all_inputs, all_outputs) != ge::SUCCESS) {
    FreeHostTensors(all_inputs);
    FreeHostTensors(all_outputs);
    return ge::FAILED;
  }
  // 编译执行
  if (model_inference->RunGraph(all_inputs, all_outputs) != ge::SUCCESS) {
    std::cerr << "Run Graph Async failed at " << i << std::endl;
    return ge::FAILED;
  }
  PrintTensorData(all_outputs[0]);
  FreeHostTensors(all_inputs);
  FreeHostTensors(all_outputs);
  std::cout << "Run inferences success" << std::endl;
  return ge::SUCCESS;
}

int main(int argc, char *argv[]) {
  Args args;
  if (!ParseArgs(args, argc, argv)) {
    std::cerr << "ERROR: invalid arguments" << std::endl;
    return EXIT_FAILURE;
  }
  if (args.help) {
    PrintHelpInfo();
    return EXIT_SUCCESS;
  }
  ModelConfig cfg = BuildModelConfig(args);
  ge::Status status = RunInference(cfg);
  if (status != ge::SUCCESS) {
    std::cerr << "RunInference failed" << std::endl;
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}