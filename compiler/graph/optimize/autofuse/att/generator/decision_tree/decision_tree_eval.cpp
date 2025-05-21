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
#include "code_printer.h"
#include "decision_tree/decision_tree_eval.h"

namespace att {
const std::string kLogFileName = "train_log";
std::string DecisionTreeEvaluator::DoEvaluating(
    const std::map<uint64_t, std::vector<std::vector<uint64_t>>> &shapes_map,
    const std::map<uint64_t, std::vector<std::vector<uint64_t>>> &tilings_map) {
  std::stringstream ss;
  for (auto &item : shapes_map) {
    auto tiling_case_id = item.first;
    auto input_shapes = item.second;
    auto output_tilings = tilings_map.at(tiling_case_id);
    auto trees = dtrees_[tiling_case_id];
    ss << "tiling case id: " << tiling_case_id << "\n";
    uint64_t col = 0u;
    for (auto &tree : trees) {
      uint64_t error_count = 0;
      uint64_t row = 0u;
      for (auto &input_shape : input_shapes) {
        auto output = tree->Predict(input_shape);
        if (output != output_tilings[row][col]) {
          error_count++;
        }
        row++;
      }
      ss << "var" << col << ":\n";
      ss << "total count: " << input_shapes.size() << " error count: " << error_count << " ";
      ss << "accuracy is " << 1.0 - static_cast<double>(error_count) / input_shapes.size() << "\n";
      col++;
    }
  }
  return ss.str();
}

ge::Status DecisionTreeEvaluator::Evaluate() {
  std::stringstream ss;
  ss << "start evaluating train set\n";
  ss << DoEvaluating(train_shapes_map_, train_tiling_map_);
  ss << "start evaluating test set\n";
  ss << DoEvaluating(test_shapes_map_, test_tiling_map_);
  char realpath_file[PATH_MAX] = {0x00};
  auto ret = realpath((tiling_func_path_ + kLogFileName).c_str(), realpath_file);
  GE_ASSERT_NOTNULL(ret);
  std::ofstream out_file(realpath_file);
  GE_ASSERT_TRUE(!out_file.is_open(), "failed to open file");
  out_file << ss.str();
  out_file.close();
  return ge::SUCCESS;
}
}  // namespace att
