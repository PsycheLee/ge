/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include <set>
#include <iostream>
#include <cmath>
#include <random>
#include <dlfcn.h>
#include "common/ge_common/util.h"
#include "decision_tree/trainer.h"
#include "code_printer.h"
#include "decision_tree/header_file/tilingdata_base.h"
#include "decision_tree/header_file/tiling_context.h"
#include "decision_tree/header_file/platform_ascendc.h"
#include "decision_tree/header_file/tiling_api.h"
#include "decision_tree/decision_tree_gen.h"
namespace att {
static const size_t TWO = 2;
static const uint64_t max_sample_size = 50000;
static const uint64_t max_sample_space_size = UINT64_MAX;
static const uint64_t max_dim_size = 256 * 1024;
static const std::string input_shapes_file = "input_shapes.h";
static const std::string tilingdata_base_header = "tilingdata_base.h";
static const std::string tiling_context_header = "tiling_context.h";
static const std::string platform_ascendc_header = "platform_ascendc.h";
static const std::string tiling_api_header = "tiling_api.h";
static const std::string tiling_func_so = "tiling_func.so";

bool DecisionTreeGenerator::SatisfyShapeRestriction(std::vector<uint64_t> input_shape) {
  // Check whether shape restrictions are satisfied, not implemented in current version
  return true;
}

void DecisionTreeGenerator::CartesionProduct(
    const std::vector<std::tuple<uint64_t, uint64_t, uint64_t>> &train_shapes_range, uint64_t cur_idx,
    std::vector<std::vector<uint64_t>> &train_shapes, std::vector<uint64_t> tmp_shape) {
  if (cur_idx == train_shapes_range.size()) {
    if (SatisfyShapeRestriction(tmp_shape)) {
      train_shapes.emplace_back(tmp_shape);
    }
    return;
  }
  auto &shape_range = train_shapes_range[cur_idx];
  auto &min_val = std::get<0>(shape_range);
  auto &max_val = std::get<1>(shape_range);
  auto &align = std::get<2>(shape_range);
  for (auto val = min_val; val <= max_val; val += align) {
    tmp_shape.emplace_back(val);
    CartesionProduct(train_shapes_range, cur_idx + 1, train_shapes, tmp_shape);
    tmp_shape.pop_back();
  }
}

void DecisionTreeGenerator::GetShape(const std::vector<std::tuple<uint64_t, uint64_t, uint64_t>> &train_shapes_range,
                                     uint64_t index, uint64_t dim_idx, std::vector<uint64_t> &shape) {
  if (dim_idx >= train_shapes_range.size()) {
    return;
  }
  uint64_t dim_size = 1u;
  for (uint64_t j = dim_idx + 1; j < train_shapes_range.size(); j++) {
    auto &range = train_shapes_range[j];
    auto &min_val = std::get<0>(range);
    auto &max_val = std::get<1>(range);
    auto &align = std::get<2>(range);
    auto range_size = (max_val - min_val + align) / align;
    dim_size *= range_size;
  }
  uint64_t cur_idx = index / dim_size;
  auto &cur_min_val = std::get<0>(train_shapes_range[dim_idx]);
  auto &cur_align = std::get<2>(train_shapes_range[dim_idx]);
  auto dim_val = cur_min_val + (cur_idx * cur_align);
  shape.emplace_back(dim_val);
  GetShape(train_shapes_range, index % dim_size, dim_idx + 1, shape);
}

void train_test_split(const std::vector<std::vector<uint64_t>> &train_inputs,
                      const std::vector<std::vector<uint64_t>> &output_tilings,
                      std::pair<std::vector<std::vector<uint64_t>>, std::vector<std::vector<uint64_t>>> &train_set,
                      std::pair<std::vector<std::vector<uint64_t>>, std::vector<std::vector<uint64_t>>> &test_set,
                      double split_ratio = 0.8) {
  auto &train_shapes = train_set.first;
  auto &train_tilings = train_set.second;
  auto &test_shapes = test_set.first;
  auto &test_tilings = test_set.second;
  auto total_size = train_inputs.size();
  uint64_t train_size = total_size * split_ratio;
  std::vector<uint64_t> data;
  for (uint64_t i = 0u; i < train_inputs.size(); i++) {
    data.emplace_back(i);
  }
  std::vector<uint64_t> out;
  std::sample(data.begin(), data.end(), std::back_inserter(out), train_size, std::mt19937{std::random_device{}()});
  for (auto &item : out) {
    train_shapes.emplace_back(train_inputs[item]);
    train_tilings.emplace_back(output_tilings[item]);
  }
  for (uint64_t i = 0; i < train_inputs.size(); i++) {
    if (std::find(out.begin(), out.end(), i) == out.end()) {
      test_shapes.emplace_back(train_inputs[i]);
      test_tilings.emplace_back(output_tilings[i]);
    }
  }
}

void GetKnownDimSize(std::pair<int64_t, int64_t> &range, uint64_t &dim_size, uint64_t &min_val, uint64_t &max_val,
                     uint32_t align) {
  range.second = std::min(static_cast<uint64_t>(range.second), max_dim_size);
  if (align != 0u) {
    min_val = (range.first + align - 1) / align * align;
    max_val = (range.second + align - 1) / align * align;
    dim_size = (max_val - min_val + align) / align;
  }
}

Status CalUpperBound(std::vector<std::pair<Expr, std::tuple<int64_t, int64_t, int64_t>>> &input_vars_range, uint64_t &upper_bound) {
  uint64_t shape_range_size = 1u;
  uint64_t unknown_range_num = 0u;
  for (auto &input_var_range : input_vars_range) {
    auto &input_var = input_var_range.first;
    auto &range_tuple = input_var_range.second;
    std::pair<int64_t, int64_t> range = {std::get<0>(range_tuple), std::get<1>(range_tuple)};
    int64_t align = std::get<2>(range_tuple);
    if (align == 0u) {
      ATTLOGE(FAILED, "align is invalid.");
      return FAILED;
    }
    uint64_t dim_size = 1u;
    uint64_t min_val = 1u;
    uint64_t max_val = 1u;
    if ((range.first == -1) && (range.second == -1)) {
      unknown_range_num++;
      continue;
    } else {
      if ((range.first < 1) || (range.second < 1) || (range.first > range.second)) {
        ATTLOGE(FAILED, "range is invalid.");
        return FAILED;
      }
      GetKnownDimSize(range, dim_size, min_val, max_val, align);
    }
    if (shape_range_size == 0u) {
      ATTLOGE(FAILED, "shape size is invalid.");
      return FAILED;
    }
    if (max_sample_space_size / shape_range_size < dim_size) {
      ATTLOGE(FAILED, "shape range is too large, exceeds UINT64_MAX. Decision tree won't be effective in this scenario.");
      return FAILED;
    }
    shape_range_size *= dim_size;
  }
  if (unknown_range_num > 0u) {
    double base = max_sample_space_size / shape_range_size;
    double exponent = 1.0 / unknown_range_num;
    upper_bound = std::pow(base, exponent);
  }
  return SUCCESS;
}

Status GenTrainShapeRange(std::vector<std::pair<Expr, std::tuple<int64_t, int64_t, int64_t>>>  &input_vars_range,
                          uint64_t upper_bound, uint64_t &shape_range_size, std::vector<std::tuple<uint64_t, uint64_t, uint64_t>> &train_shapes_range) {
  for (auto &input_var_range : input_vars_range) {
    auto &input_var = input_var_range.first;
    auto &range_tuple = input_var_range.second;
    std::pair<int64_t, int64_t> range = {std::get<0>(range_tuple), std::get<1>(range_tuple)};
    int64_t align = std::get<2>(range_tuple);
    uint64_t dim_size = 1u;
    uint64_t min_val = 1u;
    uint64_t max_val = 1u;
    if ((range.first == -1) && (range.second == -1)) {
      if (align != 0u) {
        min_val = align;
        max_val = std::min(upper_bound * align, (max_dim_size + align - 1) / align * align);
        dim_size = (max_val - min_val + align) / align;
      }
    } else {
      GetKnownDimSize(range, dim_size, min_val, max_val, align);
    }
    shape_range_size *= dim_size;
    std::tuple<uint64_t, uint64_t, uint64_t> shape_range = std::make_tuple(min_val, max_val, align);
    train_shapes_range.emplace_back(shape_range);
  }
  return SUCCESS;
}

void DecisionTreeGenerator::DumpShapes() {
  uint64_t input_var_num = 0u;
  uint64_t input_num = 0u;
  for (auto &item : tiling_case_2_trainset_) {
    input_num += item.second.size();
    if (item.second.size() > 0u) {
      input_var_num = item.second[0].size();
    }
  }
  std::stringstream ss;
  ss << "#include <map>\n#include <vector>\n#include <cstdint>\n#include <array>\n";
  ss << "std::array<std::array<uint64_t, " << (input_var_num + 1) << ">, " << input_num
     << "> input_shapes_array = {{\n";
  for (auto &item : tiling_case_2_trainset_) {
    for (auto &shape : item.second) {
      ss << "{" << item.first << ", ";
      for (auto &dim : shape) {
        ss << dim << ", ";
      }
      ss << "},\n";
    }
  }
  ss << "}};\n";
  CodePrinter printer;
  printer.AddLine(ss.str());
  printer.SaveToFile(tiling_func_path_ + input_shapes_file);
}
Status ReadConfigJson(json &config_json, const std::string &config_path) {
  std::ifstream config_file(config_path);
  if (!config_file.is_open()) {
    ATTLOGE(FAILED, "config file failed to open.");
    return FAILED;
  }
  try {
    config_file >> config_json;
  } catch (const std::exception &e) {
    ATTLOGE(FAILED, "config json failed to parse. Please check the json file");
    return FAILED;
  }
  return SUCCESS;
}

Status DecisionTreeGenerator::AddRange(Expr &input_var, json &train_range, std::vector<std::pair<Expr, std::tuple<int64_t, int64_t, int64_t>>> &train_vars_range,  std::pair<int64_t, int64_t> &range) {
  if (!train_range.contains("range")) {
    ATTLOGE(FAILED, "train range is missing.");
    return FAILED;
  }
  if (!train_range.contains("align")) {
    ATTLOGE(FAILED, "align is missing.");
    return FAILED;
  }
  auto &range_pair = train_range.at("range");
  if (!range_pair.is_array() || range_pair.size() != TWO) {
    ATTLOGE(FAILED, "train range is invalid.");
    return FAILED;
  }
  if (!train_range.at("align").is_number_integer()) {
    ATTLOGE(FAILED, "align is invalid.");
    return FAILED;
  }
  int64_t align = train_range.at("align");
  align = std::max(align, static_cast<int64_t>(1));
  int64_t min_val = range_pair[0];
  int64_t max_val = range_pair[1];
  if ((min_val > max_val) || (min_val <= 0) || (max_val <= 0)) {
    ATTLOGE(FAILED, "Minval and maxval is invalid. Correct range must be given for effective training.");
    return FAILED;
  }
  min_val = std::max(range.first, min_val);
  if (range.second != -1) {
    max_val = std::min(range.second, max_val);
  }
  if (max_val > static_cast<int64_t>(max_dim_size)) {
    ATTLOGE(FAILED, "upper bound[%ld] of input var [%s] is larger than max dim size[%ld].", max_val, input_var->Str().c_str(), max_dim_size);
  }
  if (min_val > max_val) {
    ATTLOGE(FAILED, "minval is larger than maxval.");
    return FAILED;
  }
  if (align > static_cast<int64_t>(max_dim_size)) {
    ATTLOGE(FAILED, "align is larger than max dim size.");
    return FAILED;
  }
  std::pair<Expr, std::tuple<int64_t, int64_t, int64_t>> range_tuple = {input_var, {min_val, max_val, align}};
  train_vars_range.emplace_back(range_tuple);
  return SUCCESS;
}

Status DecisionTreeGenerator::UpdateRange(ArgsManager &args_manager, std::vector<std::pair<Expr, std::tuple<int64_t, int64_t, int64_t>>> &train_vars_range) {
  json config_json;
  auto input_vars_range = args_manager.GetInputVarsRange();
  auto tiling_case_id = args_manager.GetTilingCaseId();
  if (ReadConfigJson(config_json, config_path_) != SUCCESS) {
    ATTLOGW("Read config json failed. Turn to default training process.");
    for (auto &input_var_range : input_vars_range) {
      auto &input_var = input_var_range.first;
      auto &range = input_var_range.second;
      auto align = std::max(1u, args_manager.GetVarAlignValue(input_var));
      std::pair<Expr, std::tuple<int64_t, int64_t, int64_t>> default_range = {input_var, {range.first, range.second, static_cast<int64_t>(align)}};
      train_vars_range.emplace_back(default_range);
    }
    return SUCCESS;
  }
  if (!config_json.contains(std::to_string(tiling_case_id))) {
    ATTLOGE(FAILED, "config json failed to find tiling case id.");
    return FAILED;
  }
  auto range_info = config_json.at(std::to_string(tiling_case_id));
  for (auto &input_var_range : input_vars_range) {
    auto &input_var = input_var_range.first;
    auto &range = input_var_range.second;
    if (!range_info.contains(input_var->Str())) {
      auto align = std::max(1u, args_manager.GetVarAlignValue(input_var));
      std::pair<Expr, std::tuple<int64_t, int64_t, int64_t>> default_range = {input_var, {range.first, range.second, static_cast<int64_t>(align)}};
      train_vars_range.emplace_back(default_range);
      continue;
    } else {
      if (AddRange(input_var, range_info.at(input_var->Str()), train_vars_range, range) != SUCCESS) {
        return FAILED;
      }
    }
  }
  return SUCCESS;
}

Status DecisionTreeGenerator::SampleDataSet() {
  for (auto &model_info : model_info_list_) {
    std::vector<std::tuple<uint64_t, uint64_t, uint64_t>> train_shapes_range;
    std::vector<std::vector<uint64_t>> train_shapes;
    ArgsManager args_manager(model_info);
    if (!args_manager.Process()) {
      ATTLOGE(FAILED, "Process model info failed.");
      return FAILED;
    }
    std::vector<uint64_t> dim_sizes;
    uint64_t shape_range_size = 1u;
    uint64_t upper_bound = 1u;
    std::vector<std::pair<Expr, std::tuple<int64_t, int64_t, int64_t>>> input_vars_range;
    if (UpdateRange(args_manager, input_vars_range)) {
      ATTLOGE(FAILED, "UpdateRange failed.");
      return FAILED;
    }
    if (CalUpperBound(input_vars_range, upper_bound) != SUCCESS) {
      ATTLOGE(FAILED, "CalUpperBound failed.");
      return FAILED;
    }
    if (GenTrainShapeRange(input_vars_range, upper_bound, shape_range_size, train_shapes_range) !=
        SUCCESS) {
      ATTLOGE(FAILED, "GenTrainShapeRange failed.");
      return FAILED;
    }
    if (shape_range_size > max_sample_size) {
      uint64_t interval = shape_range_size / max_sample_size;
      for (uint64_t index = 0u; index < shape_range_size; index += interval) {
        std::vector<uint64_t> sampled_shape;
        GetShape(train_shapes_range, index, 0, sampled_shape);
        if (SatisfyShapeRestriction(sampled_shape)) {
          train_shapes.emplace_back(sampled_shape);
        }
      }
    } else {
      std::vector<uint64_t> tmp_shape;
      CartesionProduct(train_shapes_range, 0, train_shapes, tmp_shape);
    }
    tiling_case_2_trainset_.emplace(model_info.tiling_case_id, train_shapes);
  }
  if (debug_mode_) {
    DumpShapes();
  }
  return SUCCESS;
}

Status DecisionTreeGenerator::InferTiling(get_tiling_t &get_tiling,
                                          std::map<uint64_t, std::vector<std::vector<uint64_t>>> &train_inputs_map,
                                          std::map<uint64_t, std::vector<std::vector<uint64_t>>> &train_tilings_map,
                                          std::map<uint64_t, std::vector<std::vector<uint64_t>>> &test_inputs_map,
                                          std::map<uint64_t, std::vector<std::vector<uint64_t>>> &test_tilings_map) {
  for (const auto &item : tiling_case_2_trainset_) {
    auto tiling_case_id = item.first;
    const auto &input_shapes = item.second;
    if (input_shapes.empty()) {
      ATTLOGE(FAILED, "input shapes is empty.");
      return FAILED;
    }
    std::vector<std::vector<uint64_t>> output_tilings;
    std::vector<std::vector<uint64_t>> train_inputs;
    for (const auto &input_shape : input_shapes) {
      std::vector<uint64_t> output_tiling;
      if (get_tiling(input_shape, output_tiling, tiling_case_id)) {
        train_inputs.emplace_back(input_shape);
        if (output_tiling.empty()) {
          ATTLOGE(FAILED, "get tiling failed.");
          return FAILED;
        }
        output_tilings.emplace_back(output_tiling);
      }
    }
    if (debug_mode_) {
      std::pair<std::vector<std::vector<uint64_t>>, std::vector<std::vector<uint64_t>>> train_set;
      std::pair<std::vector<std::vector<uint64_t>>, std::vector<std::vector<uint64_t>>> test_set;
      train_test_split(train_inputs, output_tilings, train_set, test_set);
      train_inputs_map.emplace(tiling_case_id, train_set.first);
      train_tilings_map.emplace(tiling_case_id, train_set.second);
      test_inputs_map.emplace(tiling_case_id, test_set.first);
      test_tilings_map.emplace(tiling_case_id, test_set.second);
    } else {
      train_inputs_map.emplace(tiling_case_id, train_inputs);
      train_tilings_map.emplace(tiling_case_id, output_tilings);
    }
  }
  return SUCCESS;
}

void DecisionTreeGenerator::DumpDependencyFiles() {
  std::string build_register_dir = "mkdir " + tiling_func_path_ + "register";
  std::system(build_register_dir.c_str());
  std::string build_tiling_dir = "mkdir " + tiling_func_path_ + "tiling";
  std::system(build_tiling_dir.c_str());
  std::ofstream tilingdata_base(tiling_func_path_ + "register/" + tilingdata_base_header);
  if (tilingdata_base.is_open()) {
    tilingdata_base << TILING_DATA_BASE;
    tilingdata_base.close();
  }
  std::ofstream tiling_context(tiling_func_path_ + "tiling/" + tiling_context_header);
  if (tiling_context.is_open()) {
    tiling_context << TILING_CONTEXT;
    tiling_context.close();
  }
  std::ofstream platform_ascendc(tiling_func_path_ + "tiling/" + platform_ascendc_header);
  if (platform_ascendc.is_open()) {
    platform_ascendc << PLATFORM;
    platform_ascendc.close();
  }
  std::ofstream tiling_api(tiling_func_path_ + "tiling/" + tiling_api_header);
  if (tiling_api.is_open()) {
    tiling_api << TILING_API;
    tiling_api.close();
  }
}

Status DecisionTreeGenerator::StartTrainingProcess() {
  DumpDependencyFiles();
  std::string compile_so =
      "g++ -shared -fPIC -o  " + tiling_func_so + " " + op_name_ + "_" + kDefaultTilingFuncFileName + " -I ./";
  auto ret = std::system(compile_so.c_str());
  if (ret == -1) {
    return FAILED;
  }
  void *handle = nullptr;
  std::string tiling_func_so_path = tiling_func_path_ + tiling_func_so;
  handle = dlopen(tiling_func_so_path.c_str(), RTLD_LAZY);
  if (handle == nullptr) {
    ATTLOGE(FAILED, "dlopen failed.");
    return FAILED;
  }
  GE_MAKE_GUARD(close_handle, [handle]() {
    if (handle != nullptr) {
      dlclose(handle);
    }
  });
  auto get_tiling = (get_tiling_t)dlsym(handle, "GetTiling");
  if (get_tiling == nullptr) {
    ATTLOGE(FAILED, "dlsym failed.");
    return FAILED;
  }
  std::map<uint64_t, std::vector<std::vector<uint64_t>>> train_inputs_map;
  std::map<uint64_t, std::vector<std::vector<uint64_t>>> train_tilings_map;
  std::map<uint64_t, std::vector<std::vector<uint64_t>>> test_inputs_map;
  std::map<uint64_t, std::vector<std::vector<uint64_t>>> test_tilings_map;
  if (InferTiling(get_tiling, train_inputs_map, train_tilings_map, test_inputs_map, test_tilings_map) !=
      SUCCESS) {
    ATTLOGE(FAILED, "Infer tiling failed.");
    return FAILED;
  }
  DecisionTreeTrainer trainer(train_inputs_map, train_tilings_map, test_inputs_map, test_tilings_map, tiling_func_path_, op_name_, debug_mode_,
                              high_precision_);
  if (trainer.DoTraining() == FAILED) {
    ATTLOGE(FAILED, "do training failed.");
    return FAILED;
  }
  return SUCCESS;
}
Status DecisionTreeGenerator::GenDecisionTree() {
  if (SampleDataSet() != SUCCESS) {
    ATTLOGE(FAILED, "Sample dataset failed.");
    return FAILED;
  }
  if (StartTrainingProcess() != SUCCESS) {
    ATTLOGE(FAILED, "Start training process failed.");
    return FAILED;
  }
  return SUCCESS;
}
}  // namespace att