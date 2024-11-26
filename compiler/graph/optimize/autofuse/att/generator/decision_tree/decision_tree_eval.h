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

#ifndef ATT_DECISION_TREE_EVAL_H_
#define ATT_DECISION_TREE_EVAL_H_
#include <set>
#include <vector>
#include <string>
#include <algorithm>
#include "log.h"
#include "dtree.h"
#include "error_code.h"
#include "common_utils/error_code.h"
#include "base/model_info.h"
#include "preprocess/args_manager.h"
#include "base/att_const_values.h"

namespace att {
class DecisionTreeEvaluator {
 public:
  DecisionTreeEvaluator(const std::map<uint64_t, std::vector<DecisionTreeRegressor *>> &dtrees,
                        const std::map<uint64_t, std::vector<std::vector<uint64_t>>> &train_shapes_map,
                        const std::map<uint64_t, std::vector<std::vector<uint64_t>>> &train_tiling_map,
                        const std::map<uint64_t, std::vector<std::vector<uint64_t>>> &test_shapes_map,
                        const std::map<uint64_t, std::vector<std::vector<uint64_t>>> &test_tiling_map,
                        const std::string &tiling_func_path)
      : dtrees_(dtrees),
        train_shapes_map_(train_shapes_map),
        train_tiling_map_(train_tiling_map),
        test_shapes_map_(test_shapes_map),
        test_tiling_map_(test_tiling_map),
        tiling_func_path_(tiling_func_path) {}
  ~DecisionTreeEvaluator() = default;
  // main entrance
  Status Evaluate();

 private:
  // evaluate
  std::string DoEvaluating(const std::map<uint64_t, std::vector<std::vector<uint64_t>>> &shapes_map,
                           const std::map<uint64_t, std::vector<std::vector<uint64_t>>> &tilings_map);
  std::map<uint64_t, std::vector<DecisionTreeRegressor *>> dtrees_;
  std::map<uint64_t, std::vector<std::vector<uint64_t>>> train_shapes_map_;
  std::map<uint64_t, std::vector<std::vector<uint64_t>>> train_tiling_map_;
  std::map<uint64_t, std::vector<std::vector<uint64_t>>> test_shapes_map_;
  std::map<uint64_t, std::vector<std::vector<uint64_t>>> test_tiling_map_;
  std::string tiling_func_path_;
};
}  // namespace att
#endif  // ATT_DECISION_TREE_EVAL_H_
