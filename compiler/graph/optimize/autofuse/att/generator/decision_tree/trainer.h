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

#ifndef ATT_TRAINER_H_
#define ATT_TRAINER_H_
#include <iostream>
#include <map>
#include <vector>
#include <sstream>
#include <fstream>
#include "dtree.h"
#include "common/checker.h"
#include "error_code.h"
#include "common_utils/error_code.h"

namespace att {
class DecisionTreeTrainer {
 public:
  DecisionTreeTrainer(const std::map<uint64_t, std::vector<std::vector<uint64_t>>> &train_inputs_map,
                      const std::map<uint64_t, std::vector<std::vector<uint64_t>>> &train_tilings_map,
                      const std::map<uint64_t, std::vector<std::vector<uint64_t>>> &test_inputs_map,
                      const std::map<uint64_t, std::vector<std::vector<uint64_t>>> &test_tilings_map,
                      const std::string &tiling_func_path, const std::string &op_name, const bool &debug_mode, const bool high_precision = false)
      : train_inputs_map_(train_inputs_map),
        train_tilings_map_(train_tilings_map),
        test_inputs_map_(test_inputs_map),
        test_tilings_map_(test_tilings_map),
        tiling_func_path_(tiling_func_path),
        op_name_(op_name),
        debug_mode_(debug_mode),
        high_precision_(high_precision) {};
  ~DecisionTreeTrainer() {
    for (auto &item : dtrees_) {
      for (auto &tree : item.second) {
        if (tree != nullptr) {
          delete tree;
          tree = nullptr;
        }
      }
    }
  };
  // main entrance
  Status DoTraining();

 private:
  // generate framework
  void GenMainCode();
  // generate include
  void GenCommCode();
  // cache gen
  void GenCache(const std::vector<std::vector<uint64_t>> &train_inputs,
                const std::vector<std::vector<uint64_t>> &train_tilings);
  // build decision tree
  void BuildDT(const std::vector<std::vector<uint64_t>> &input_shapes,
               const std::vector<std::vector<uint64_t>> &output_tilings, uint64_t tiling_case_id,
               std::vector<std::string> &dt_strs, std::vector<DecisionTreeRegressor *> &trees);
  // entrance func
  void GenEntranceFunc(uint64_t out_tilings_num);
  // trainset input features
  std::map<uint64_t, std::vector<std::vector<uint64_t>>> train_inputs_map_;
  // trainset labels
  std::map<uint64_t, std::vector<std::vector<uint64_t>>> train_tilings_map_;
  // testset input features
  std::map<uint64_t, std::vector<std::vector<uint64_t>>> test_inputs_map_;
  // testset labels
  std::map<uint64_t, std::vector<std::vector<uint64_t>>> test_tilings_map_;
  // key: tilingcaseid, value: code of decision tree
  std::map<uint64_t, std::vector<std::string>> dt_map_;
  // key: tilingcaseid, value: decision tree
  std::map<uint64_t, std::vector<DecisionTreeRegressor *>> dtrees_;
  std::stringstream ss_;
  std::string tiling_func_path_;
  std::string op_name_;
  bool debug_mode_{false};
  // true: enable cache, false: disable cache
  bool high_precision_{false};
};
}  // namespace att
#endif  // ATT_TRAINER_H_