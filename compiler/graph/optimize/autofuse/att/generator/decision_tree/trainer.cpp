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
#include "decision_tree/trainer.h"
#include "decision_tree/decision_tree_eval.h"
#include "cache_gen/cache_gen.h"
namespace att {
const std::string dt_header_file = "decision_tree.h";
void DecisionTreeTrainer::BuildDT(const std::vector<std::vector<uint64_t>> &input_shapes,
                                  const std::vector<std::vector<uint64_t>> &output_tilings, uint64_t tiling_case_id,
                                  std::vector<std::string> &dt_strs, std::vector<DecisionTreeRegressor *> &trees) {
  uint64_t idx = 0u;
  auto input_row = input_shapes.size();
  auto input_col = input_shapes[0].size();
  MatData<uint64_t> input_features(input_row, input_col);
  for (size_t i = 0U; i < input_row; ++i) {
    for (size_t j = 0U; j < input_col; ++j) {
      input_features(i, j) = input_shapes[i][j];
    }
  }
  if (debug_mode_) {
    input_features.PrintMatToFile(tiling_func_path_ + "input_shapes_" + std::to_string(tiling_case_id) + ".txt");
  }
  for (uint64_t i = 0u; i < output_tilings[0].size(); i++) {
    std::vector<uint64_t> output_features;
    for (auto output_tiling : output_tilings) {
      output_features.emplace_back(output_tiling[i]);
    }
    auto output_row = output_features.size();
    MatData<uint64_t> labels(output_row, 1);
    for (size_t i = 0U; i < output_row; ++i) {
      labels(i, 0) = output_features[i];
    }
    if (debug_mode_) {
      labels.PrintMatToFile(tiling_func_path_ + "output_tilings_" + std::to_string(tiling_case_id) + "_" + std::to_string(idx) + ".txt");
    }
    DecisionTreeRegressor *tree = new (std::nothrow) DecisionTreeRegressor();
    const double mse = tree->Train(input_features, labels);
    std::vector<std::string> features;
    for (size_t i = 0; i < input_features.GetCols(); i++) {
      features.push_back("cols_" + std::to_string(i));
    }
    std::string dt_str = att::DecisionTreeRegressor::Serialize(*tree, features);
    trees.emplace_back(tree);
    dt_strs.emplace_back(dt_str);
    idx++;
  }
}
Status DecisionTreeTrainer::DoTraining() {
  GenCommCode();
  for (auto &item : train_inputs_map_) {
    auto &tiling_case_id = item.first;
    auto &input_shapes = item.second;
    if (train_tilings_map_.find(tiling_case_id) == train_tilings_map_.end()) {
      return FAILED;
    }
    auto &output_tilings = train_tilings_map_[tiling_case_id];
    std::vector<std::string> dt_strs;
    if (input_shapes.empty()) {
      ATTLOGE(FAILED, "input shapes is empty.");
      return FAILED;
    }
    if (output_tilings.empty()) {
      ATTLOGE(FAILED, "output tilings is empty.");
      return FAILED;
    }
    std::vector<DecisionTreeRegressor *> trees;
    BuildDT(input_shapes, output_tilings, tiling_case_id, dt_strs, trees);
    dtrees_.emplace(tiling_case_id, trees);
    dt_map_.emplace(tiling_case_id, dt_strs);
  }
  if (debug_mode_) {
    DecisionTreeEvaluator eval(dtrees_, train_inputs_map_, train_tilings_map_, test_inputs_map_, test_tilings_map_,
                               tiling_func_path_);
    if (eval.Evaluate() != SUCCESS) {
      ATTLOGW("Eval decision tree failed");
    }
  }
  GenMainCode();
  std::ofstream out_file(tiling_func_path_  + op_name_ + "_" + dt_header_file);
  if (out_file.is_open()) {
    out_file << ss_.str();
    out_file.close();
  } else {
    ATTLOGW("failed to open file");
    return FAILED;
  }
  return SUCCESS;
}
void DecisionTreeTrainer::GenCommCode() {
  ss_ << "#pragma once\n";
  ss_ << "#include <array>\n";
  ss_ << "#include <cstdint>\n";
  ss_ << "#include <cstddef>\n";
  ss_ << "#include <algorithm>\n";
}
void DecisionTreeTrainer::GenCache(const std::vector<std::vector<uint64_t>> &train_inputs,
                                   const std::vector<std::vector<uint64_t>> &train_tilings) {
  CacheGen cache_gen(train_inputs, train_tilings);
  auto cache_code = cache_gen.GenCode();
  ss_ << cache_code;
}
void DecisionTreeTrainer::GenEntranceFunc(uint64_t out_tilings_num) {
  ss_ << "static bool AttDTInit(const std::array<uint64_t, INPUT_LENGTH> &input_features, std::array<uint64_t, "
         "OUTPUT_LENGTH>& out_tilings) {\n";
  if (high_precision_) {
    ss_ << "  if (AttCache(input_features, out_tilings)) {\n";
    ss_ << "    return true;\n";
    ss_ << "  }\n";
  }
  for (uint64_t i = 0u; i < out_tilings_num; i++) {
    ss_ << "  out_tilings[" << i << "] = DTVar" << i << "(input_features);\n";
  }
  ss_ << "  return false;\n}\n";
}
void DecisionTreeTrainer::GenMainCode() {
  for (const auto &item : dt_map_) {
    ss_ << "namespace tilingcase" << item.first << " {\n";
    auto input_features = train_inputs_map_[item.first];
    ss_ << "constexpr std::size_t INPUT_LENGTH = " << input_features[0].size() << ";\n";
    ss_ << "constexpr std::size_t OUTPUT_LENGTH = " << item.second.size() << ";\n";
    if (high_precision_) {
      GenCache(train_inputs_map_[item.first], train_tilings_map_[item.first]);
    }
    uint64_t idx = 0;
    for (const auto &dt_str : item.second) {
      ss_ << "static inline uint64_t DTVar" << idx++
          << "(const std::array<uint64_t, INPUT_LENGTH> &feature_vector) {\n";
      ss_ << "  " << dt_str << "\n";
      ss_ << "}\n";
    }
    GenEntranceFunc(item.second.size());
    ss_ << "}\n";
  }
}
}  // namespace att