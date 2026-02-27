/**
* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MODELINFERENCE_H
#define MODELINFERENCE_H

#include <acl_base.h>
#include <acl_rt.h>
#include <condition_variable>
#include "ge/ge_api.h"
#include <string>
#include <vector>
#include <memory>
#include <functional>
#include <queue>
#include <thread>
#include <map>
#include <atomic>

namespace gerec {
enum class ModelType {
  kTensorflow,
  kAir,
  kOnnx,
  kEnd
};

struct TensorSpec {
  std::string name;
  ge::DataType dtype;
  gert::StorageShape shape;
  gert::StorageFormat format;
};

struct InferenceParams {
  std::string model_path_;
  ModelType model_type_;
  uint64_t device_id_;
  std::map<ge::AscendString, ge::AscendString> parser_params_;
};

struct ModelConfig {
  std::string model_path;
  ModelType model_type;
  uint64_t device_id;
  std::vector<TensorSpec> input_specs;
  std::vector<TensorSpec> output_specs;
  std::map<ge::AscendString, ge::AscendString> parser_params;
};

class ModelInference {
public:
  class Builder;
  explicit ModelInference(const InferenceParams &inference_params);
  ~ModelInference();
  ge::Status Init();
  ge::Status Compile();
  ge::Status RunGraph(const std::shared_ptr<std::vector<gert::Tensor>> &host_inputs,
                      const std::shared_ptr<std::vector<gert::Tensor>> &host_outputs);

  class Builder {
  public:
    explicit Builder(const std::string& model_path, const ModelType& model_type, uint64_t device_id);
    Builder &GraphParserParams(const std::map<ge::AscendString, ge::AscendString> &parser_params);
    std::unique_ptr<ModelInference> Build();

  private:
    InferenceParams infer_params_;
  };

private:
ge::Status ConstructInputOutputDeviceTensor(
    const std::shared_ptr<std::vector<gert::Tensor>> &host_inputs,
    const std::shared_ptr<std::vector<gert::Tensor>> &host_outputs,
    std::vector<gert::Tensor> &device_inputs,
    std::vector<gert::Tensor> &device_outputs);
  std::unique_ptr<ge::Graph> ParseGraph();
  std::string model_path_;
  ModelType model_type_;
  uint64_t device_id_{0UL};
  uint32_t graph_id_{0UL};
  std::shared_ptr<ge::Session> session_;
  std::map<ge::AscendString, ge::AscendString> parser_params_;
  aclrtStream stream_;
};
} // namespace gerec

#endif  // MODELINFERENCE_H