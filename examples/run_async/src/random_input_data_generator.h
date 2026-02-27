/**
* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef RANDOM_INPUT_DATA_GENERATOR_H
#define RANDOM_INPUT_DATA_GENERATOR_H
#include <acl.h>
#include <map>
#include <string>
#include <vector>
#include <random>

namespace gerec {
struct TensorSpec {
  std::string name;
  ge::DataType dtype;
  gert::StorageShape shape;
  gert::StorageFormat format;
};

struct ModelConfig {
  std::string model_path;
  std::string model_type;
  std::vector<TensorSpec> input_specs;
  std::vector<TensorSpec> output_specs;
  std::map<ge::AscendString, ge::AscendString> parser_params;
};
ge::Status PrepareHostData(const ModelConfig &cfg,
    std::shared_ptr<std::vector<gert::Tensor>> &all_inputs,
    std::shared_ptr<std::vector<gert::Tensor>> &all_outputs);
}
#endif // RANDOM_INPUT_DATA_GENERATOR_H