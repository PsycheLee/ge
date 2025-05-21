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
static const size_t kTwo = 2;
static const uint64_t kMaxSampleSize = 50000;
static const uint64_t kMaxSampleSpaceSize = UINT64_MAX;
static const uint64_t kMaxDimSize = 256UL * 1024UL;
static const std::string kInputShapesFile = "input_shapes.h";
static const std::string kTilingDataBaseHeader = "tilingdata_base.h";
static const std::string kTilingContextHeader = "tiling_context.h";
static const std::string kPlatformAscendCHeader = "platform_ascendc.h";
static const std::string kTilingApiHeader = "tiling_api.h";
static const std::string kTilingFuncSo = "tiling_func.so";

void DecisionTreeGenerator::CartesionProduct(
    const std::vector<std::tuple<uint64_t, uint64_t, uint64_t>> &train_shapes_range, uint64_t cur_idx,
    std::vector<std::vector<uint64_t>> &train_shapes, std::vector<uint64_t> tmp_shape) {
  if (cur_idx == train_shapes_range.size()) {
    train_shapes.emplace_back(tmp_shape);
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

void TrainTestSplit(const std::vector<std::vector<uint64_t>> &train_inputs,
                      const std::vector<std::vector<uint64_t>> &output_tilings,
                      std::pair<std::vector<std::vector<uint64_t>>, std::vector<std::vector<uint64_t>>> &train_set,
                      std::pair<std::vector<std::vector<uint64_t>>, std::vector<std::vector<uint64_t>>> &test_set,
                      double split_ratio = 0.8) {
  auto &train_shapes = train_set.first;
  auto &train_tilings = train_set.second;
  auto &test_shapes = test_set.first;
  auto &test_tilings = test_set.second;
  auto total_size = train_inputs.size();
  uint64_t train_size = static_cast<uint64_t>(total_size * split_ratio);
  std::vector<uint64_t> indice;
  for (uint64_t i = 0u; i < total_size; i++) {
    indice.emplace_back(i);
  }
  std::mt19937 generator(std::random_device{}());
  std::shuffle(indice.begin(), indice.end(), generator);
  for (uint32_t i = 0u; i < train_size; ++i) {
    uint64_t index = indice[i];
    train_shapes.emplace_back(train_inputs[index]);
    train_tilings.emplace_back(output_tilings[index]);
  }
  for (uint32_t j = train_size; j < total_size; ++j) {
    uint64_t index = indice[j];
    test_shapes.emplace_back(train_inputs[index]);
    test_tilings.emplace_back(output_tilings[index]);
  }
}

void GetKnownDimSize(std::pair<int64_t, int64_t> &range, uint64_t &dim_size, uint64_t &min_val, uint64_t &max_val,
                     uint32_t align) {
  range.second = std::min(static_cast<uint64_t>(range.second), kMaxDimSize);
  if (align != 0u) {
    min_val = (range.first + align - 1) / align * align;
    max_val = (range.second + align - 1) / align * align;
    dim_size = (max_val - min_val + align) / align;
  }
}

ge::Status CalUpperBound(std::vector<std::pair<Expr, std::tuple<int64_t, int64_t, int64_t>>> &input_vars_range, uint64_t &upper_bound) {
  uint64_t shape_range_size = 1u;
  uint64_t unknown_range_num = 0u;
  for (auto &input_var_range : input_vars_range) {
    auto &range_tuple = input_var_range.second;
    std::pair<int64_t, int64_t> range = {std::get<0>(range_tuple), std::get<1>(range_tuple)};
    int64_t align = std::get<2>(range_tuple);
    GE_ASSERT_TRUE(align != 0u, "align is invalid.");
    uint64_t dim_size = 1u;
    uint64_t min_val = 1u;
    uint64_t max_val = 1u;
    if ((range.first == -1) && (range.second == -1)) {
      unknown_range_num++;
      continue;
    } else {
      GE_ASSERT_TRUE(range.first >= 1, "range[%ld] lower bound should >= 1.", range.first);
      GE_ASSERT_TRUE(range.second >= 1, "range[%ld] upper bound should >= 1.", range.second);
      GE_ASSERT_TRUE(range.first <= range.second, "lower bound[%ld] should <= upper bound[%ld].", range.first,
                     range.second);
      GetKnownDimSize(range, dim_size, min_val, max_val, align);
    }
    GE_ASSERT_TRUE(shape_range_size != 0u, "shape size[%lu] should be 0.", shape_range_size);
    GE_ASSERT_TRUE(((kMaxSampleSpaceSize / shape_range_size) >= dim_size),
                   "shape range is too large, exceeds UINT64_MAX. Decision tree won't be effective in this scenario，"
                   "kMaxSampleSpaceSize[%lu], shape_range_size[%lu], dim_size[%lu].",
                   kMaxSampleSpaceSize, shape_range_size, dim_size);
    shape_range_size *= dim_size;
  }
  if (unknown_range_num > 0u) {
    double base = static_cast<double>(kMaxSampleSpaceSize) / shape_range_size;
    double exponent = 1.0 / unknown_range_num;
    upper_bound = static_cast<uint64_t>(std::pow(base, exponent));
  }
  return ge::SUCCESS;
}

ge::Status GenTrainShapeRange(std::vector<std::pair<Expr, std::tuple<int64_t, int64_t, int64_t>>> &input_vars_range,
                          uint64_t upper_bound, uint64_t &shape_range_size, std::vector<std::tuple<uint64_t, uint64_t, uint64_t>> &train_shapes_range) {
  for (auto &input_var_range : input_vars_range) {
    auto &range_tuple = input_var_range.second;
    std::pair<int64_t, int64_t> range = {std::get<0>(range_tuple), std::get<1>(range_tuple)};
    int64_t align = std::get<2>(range_tuple);
    uint64_t dim_size = 1u;
    uint64_t min_val = 1u;
    uint64_t max_val = 1u;
    if ((range.first == -1) && (range.second == -1)) {
      if (align != 0u) {
        min_val = align;
        max_val = std::min(upper_bound * align, (kMaxDimSize + align - 1) / align * align);
        dim_size = (max_val - min_val + align) / align;
      }
    } else {
      GetKnownDimSize(range, dim_size, min_val, max_val, align);
    }
    shape_range_size *= dim_size;
    std::tuple<uint64_t, uint64_t, uint64_t> shape_range = std::make_tuple(min_val, max_val, align);
    train_shapes_range.emplace_back(shape_range);
  }
  return ge::SUCCESS;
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
  ge::CodePrinter printer;
  printer.AddLine(ss.str());
  printer.SaveToFile(tiling_func_path_ + kInputShapesFile);
}
ge::Status ReadConfigJson(json &config_json, const std::string &config_path) {
  ge::char_t realpath_file[PATH_MAX] = {0x00};
  GE_ASSERT_NOTNULL(realpath(config_path.c_str(), realpath_file));
  std::ifstream config_file(realpath_file);
  GE_ASSERT_TRUE(config_file.is_open(), "config file failed to open.");
  try {
    config_file >> config_json;
  } catch (const std::exception &e) {
    GELOGE(ge::FAILED, "config json failed to parse. Please check the json file");
    return ge::FAILED;
  }
  return ge::SUCCESS;
}

ge::Status DecisionTreeGenerator::AddRange(Expr &input_var, json &train_range, std::vector<std::pair<Expr, std::tuple<int64_t, int64_t, int64_t>>> &train_vars_range,  std::pair<int64_t, int64_t> &range) const {
  GE_ASSERT_TRUE(train_range.contains("range"), "train range is missing.");
  GE_ASSERT_TRUE(train_range.contains("align"), "align is missing.");
  auto &range_pair = train_range.at("range");
  GE_ASSERT_TRUE(range_pair.is_array() && range_pair.size() == kTwo, "train range is invalid.");
  GE_ASSERT_TRUE(train_range.at("align").is_number_integer(), "align is invalid.");
  int64_t align = train_range.at("align");
  align = std::max(align, static_cast<int64_t>(1));
  int64_t min_val = range_pair[0];
  int64_t max_val = range_pair[1];
  GE_ASSERT_TRUE(min_val <= max_val, "Minval[%ld] and maxval[%ld] is invalid.", min_val, max_val);
  GE_ASSERT_TRUE(min_val > 0, "Minval[%ld] is invalid.", min_val);
  GE_ASSERT_TRUE(max_val > 0, "Maxval[%ld] is invalid.", max_val);
  min_val = std::max(range.first, min_val);
  if (range.second != -1) {
    max_val = std::min(range.second, max_val);
  }
  if (max_val > static_cast<int64_t>(kMaxDimSize)) {
    GELOGE(ge::FAILED, "upper bound[%ld] of input var [%s] is larger than max dim size[%ld].", max_val, input_var.Str().get(), kMaxDimSize);
  }
  GE_ASSERT_TRUE(min_val <= max_val, "minval is larger than maxval.");
  GE_ASSERT_TRUE(align <= static_cast<int64_t>(kMaxDimSize), "align is larger than max dim size.");
  std::pair<Expr, std::tuple<int64_t, int64_t, int64_t>> range_tuple = {input_var, {min_val, max_val, align}};
  train_vars_range.emplace_back(range_tuple);
  return ge::SUCCESS;
}

ge::Status DecisionTreeGenerator::UpdateRange(ArgsManager &args_manager, std::vector<std::pair<Expr, std::tuple<int64_t, int64_t, int64_t>>> &train_vars_range) {
  json config_json;
  auto input_vars_range = args_manager.GetInputVarsRange();
  auto tiling_case_id = args_manager.GetTilingCaseId();
  if (ReadConfigJson(config_json, config_path_) != ge::SUCCESS) {
    GELOGW("Read config json failed. Turn to default training process.");
    for (auto &input_var_range : input_vars_range) {
      auto &input_var = input_var_range.first;
      auto &range = input_var_range.second;
      auto align = std::max(1u, args_manager.GetVarAlignValue(input_var));
      std::pair<Expr, std::tuple<int64_t, int64_t, int64_t>> default_range = {input_var, {range.first, range.second, static_cast<int64_t>(align)}};
      train_vars_range.emplace_back(default_range);
    }
    return ge::SUCCESS;
  }
  GE_ASSERT_TRUE(config_json.contains(std::to_string(tiling_case_id)), "config json failed to find tiling case id.");
  auto range_info = config_json.at(std::to_string(tiling_case_id));
  for (auto &input_var_range : input_vars_range) {
    auto &input_var = input_var_range.first;
    auto &range = input_var_range.second;
    if (!range_info.contains(Str(input_var))) {
      auto align = std::max(1u, args_manager.GetVarAlignValue(input_var));
      std::pair<Expr, std::tuple<int64_t, int64_t, int64_t>> default_range = {input_var, {range.first, range.second, static_cast<int64_t>(align)}};
      train_vars_range.emplace_back(default_range);
      continue;
    } else {
      GE_ASSERT_SUCCESS(AddRange(input_var, range_info.at(Str(input_var)), train_vars_range, range));
    }
  }
  return ge::SUCCESS;
}

ge::Status DecisionTreeGenerator::SampleDataSet() {
  for (auto &model_info : model_info_list_) {
    std::vector<std::tuple<uint64_t, uint64_t, uint64_t>> train_shapes_range;
    std::vector<std::vector<uint64_t>> train_shapes;
    ArgsManager args_manager(model_info);
    GE_ASSERT_TRUE(args_manager.Process(), "Process model info failed.");
    std::vector<uint64_t> dim_sizes;
    uint64_t shape_range_size = 1u;
    uint64_t upper_bound = 1u;
    std::vector<std::pair<Expr, std::tuple<int64_t, int64_t, int64_t>>> input_vars_range;
    GE_ASSERT_SUCCESS(UpdateRange(args_manager, input_vars_range), "UpdateRange failed.");
    GE_ASSERT_SUCCESS(CalUpperBound(input_vars_range, upper_bound), "CalUpperBound failed.");
    GE_ASSERT_SUCCESS(GenTrainShapeRange(input_vars_range, upper_bound, shape_range_size, train_shapes_range),
                      "GenTrainShapeRange failed.");
    if (shape_range_size > kMaxSampleSize) {
      uint64_t interval = shape_range_size / kMaxSampleSize;
      for (uint64_t index = 0u; index < shape_range_size; index += interval) {
        std::vector<uint64_t> sampled_shape;
        GetShape(train_shapes_range, index, 0, sampled_shape);
        train_shapes.emplace_back(sampled_shape);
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
  return ge::SUCCESS;
}

ge::Status DecisionTreeGenerator::InferTiling(GetTilingT &get_tiling,
                                          std::map<uint64_t, std::vector<std::vector<uint64_t>>> &train_inputs_map,
                                          std::map<uint64_t, std::vector<std::vector<uint64_t>>> &train_tilings_map,
                                          std::map<uint64_t, std::vector<std::vector<uint64_t>>> &test_inputs_map,
                                          std::map<uint64_t, std::vector<std::vector<uint64_t>>> &test_tilings_map) {
  for (const auto &item : tiling_case_2_trainset_) {
    auto tiling_case_id = item.first;
    const auto &input_shapes = item.second;
    GE_ASSERT_TRUE(!input_shapes.empty(), "input shapes is empty.");
    std::vector<std::vector<uint64_t>> output_tilings;
    std::vector<std::vector<uint64_t>> train_inputs;
    for (const auto &input_shape : input_shapes) {
      std::vector<uint64_t> output_tiling;
      if (get_tiling(input_shape, output_tiling, tiling_case_id)) {
        train_inputs.emplace_back(input_shape);
        GE_ASSERT_TRUE(!output_tiling.empty(), "output shapes is empty.");
        output_tilings.emplace_back(output_tiling);
      }
    }
    if (debug_mode_) {
      std::pair<std::vector<std::vector<uint64_t>>, std::vector<std::vector<uint64_t>>> train_set;
      std::pair<std::vector<std::vector<uint64_t>>, std::vector<std::vector<uint64_t>>> test_set;
      TrainTestSplit(train_inputs, output_tilings, train_set, test_set);
      train_inputs_map.emplace(tiling_case_id, train_set.first);
      train_tilings_map.emplace(tiling_case_id, train_set.second);
      test_inputs_map.emplace(tiling_case_id, test_set.first);
      test_tilings_map.emplace(tiling_case_id, test_set.second);
    } else {
      train_inputs_map.emplace(tiling_case_id, train_inputs);
      train_tilings_map.emplace(tiling_case_id, output_tilings);
    }
  }
  return ge::SUCCESS;
}

ge::Status DecisionTreeGenerator::DumpDependencyFiles() {
  std::string build_register_dir = "mkdir " + tiling_func_path_ + "register";
  int ret1 = std::system(build_register_dir.c_str());
  std::string build_tiling_dir = "mkdir " + tiling_func_path_ + "tiling";
  int ret2 = std::system(build_tiling_dir.c_str());
  GE_ASSERT_TRUE((ret1 == 0 && ret2 == 0), "mkdir failed");
  ge::char_t realpath_base[PATH_MAX] = {0x00};
  GE_ASSERT_NOTNULL(realpath((tiling_func_path_ + "register/" + kTilingDataBaseHeader).c_str(), realpath_base),
                  "Tilingdata_base file unfound.");
  std::ofstream tilingdata_base(realpath_base);
  if (tilingdata_base.is_open()) {
    tilingdata_base << TILING_DATA_BASE;
    tilingdata_base.close();
  }
  ge::char_t realpath_context[PATH_MAX] = {0x00};
  GE_ASSERT_NOTNULL(realpath((tiling_func_path_ + "tiling/" + kTilingContextHeader).c_str(), realpath_context),
                  "Tiling_context file unfound.");
  std::ofstream tiling_context(realpath_context);
  if (tiling_context.is_open()) {
    tiling_context << TILING_CONTEXT;
    tiling_context.close();
  }
  ge::char_t realpath_platform[PATH_MAX] = {0x00};
  GE_ASSERT_NOTNULL(realpath((tiling_func_path_ + "tiling/" + kPlatformAscendCHeader).c_str(), realpath_platform),
                  "Platform file unfound.");
  std::ofstream platform_ascendc(realpath_platform);
  if (platform_ascendc.is_open()) {
    platform_ascendc << PLATFORM;
    platform_ascendc.close();
  }
  ge::char_t realpath_api[PATH_MAX] = {0x00};
  GE_ASSERT_NOTNULL(realpath((tiling_func_path_ + "tiling/" + kTilingApiHeader).c_str(), realpath_api),
                  "Tiling_api file unfound.");
  std::ofstream tiling_api(realpath_api);
  if (tiling_api.is_open()) {
    tiling_api << TILING_API;
    tiling_api.close();
  }
  return ge::SUCCESS;
}

ge::Status DecisionTreeGenerator::StartTrainingProcess() {
  GE_ASSERT_SUCCESS(DumpDependencyFiles());
  std::string compile_so =
      "g++ -shared -fPIC -o  " + kTilingFuncSo + " " + op_name_ + "_" + kDefaultTilingFuncFileName + " -I ./";
  ge::char_t realpath_so[PATH_MAX] = {0x00};
  GE_ASSERT_NOTNULL(realpath(compile_so.c_str(), realpath_so));
  auto ret = std::system(realpath_so);
  GE_ASSERT_TRUE(ret != -1);
  void *handle = nullptr;
  std::string tiling_func_so_path = tiling_func_path_ + kTilingFuncSo;
  char realpath_file[PATH_MAX] = {0x00};
  auto file_ret = realpath(tiling_func_so_path.c_str(), realpath_file);
  GE_ASSERT_NOTNULL(file_ret);
  handle = dlopen(realpath_file, RTLD_LAZY);
  GE_ASSERT_NOTNULL(handle);
  GE_MAKE_GUARD(close_handle, [handle]() {
    if (handle != nullptr) {
      dlclose(handle);
    }
  });
  auto get_tiling = (GetTilingT)dlsym(handle, "GetTiling");
  GE_ASSERT_NOTNULL(get_tiling, "dlsym failed.");
  std::map<uint64_t, std::vector<std::vector<uint64_t>>> train_inputs_map;
  std::map<uint64_t, std::vector<std::vector<uint64_t>>> train_tilings_map;
  std::map<uint64_t, std::vector<std::vector<uint64_t>>> test_inputs_map;
  std::map<uint64_t, std::vector<std::vector<uint64_t>>> test_tilings_map;
  GE_ASSERT_SUCCESS(InferTiling(get_tiling, train_inputs_map, train_tilings_map, test_inputs_map, test_tilings_map), "Infer tiling failed.");
  DecisionTreeTrainer trainer(train_inputs_map, train_tilings_map, test_inputs_map, test_tilings_map, tiling_func_path_,
                              op_name_, debug_mode_, high_precision_);
  GE_ASSERT_SUCCESS(trainer.DoTraining(), "do training failed.");
  return ge::SUCCESS;
}
ge::Status DecisionTreeGenerator::GenDecisionTree() {
  GE_ASSERT_SUCCESS(SampleDataSet(), "Sample dataset failed.");
  GE_ASSERT_SUCCESS(StartTrainingProcess(), "do training failed.");
  return ge::SUCCESS;
}
}  // namespace att
