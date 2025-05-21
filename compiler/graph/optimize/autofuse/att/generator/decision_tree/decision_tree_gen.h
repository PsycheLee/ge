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

#ifndef ATT_DECISION_TREE_GENERATOR_H_
#define ATT_DECISION_TREE_GENERATOR_H_
#include <set>
#include <vector>
#include <string>
#include <algorithm>
#include "nlohmann/json.hpp"
#include "base/model_info.h"
#include "preprocess/args_manager.h"
#include "base/att_const_values.h"
#include "external/ge_common/ge_api_types.h"

using json = nlohmann::json;
using GetTilingT = bool (*)(std::vector<uint64_t>, std::vector<uint64_t> &, uint64_t);

namespace att {
class DecisionTreeGenerator {
 public:
  DecisionTreeGenerator(const std::vector<ModelInfo> &model_info_list, const std::string &op_name,
                        const std::string &tiling_func_path, const bool &debug_mode, const bool high_precision = false,
                        const std::string &config_path = "")
      : model_info_list_(model_info_list),
        op_name_(op_name),
        tiling_func_path_(tiling_func_path),
        debug_mode_(debug_mode),
        high_precision_(high_precision),
        config_path_(config_path) {}
  ~DecisionTreeGenerator() = default;
  // main entrance
  ge::Status GenDecisionTree();

 private:
  // sample shape by index
  void GetShape(const std::vector<std::tuple<uint64_t, uint64_t, uint64_t>> &train_shapes_range, uint64_t index,
                uint64_t dim_idx, std::vector<uint64_t> &shape);
  // sample all shapes using cartesion product
  void CartesionProduct(const std::vector<std::tuple<uint64_t, uint64_t, uint64_t>> &train_shapes_range,
                        uint64_t cur_idx, std::vector<std::vector<uint64_t>> &train_shapes,
                        std::vector<uint64_t> tmp_shape);
  // infer tiling labels for trainset/testset
  ge::Status InferTiling(GetTilingT &get_tiling,
                     std::map<uint64_t, std::vector<std::vector<uint64_t>>> &train_inputs_map,
                     std::map<uint64_t, std::vector<std::vector<uint64_t>>> &train_tilings_map,
                     std::map<uint64_t, std::vector<std::vector<uint64_t>>> &test_inputs_map,
                     std::map<uint64_t, std::vector<std::vector<uint64_t>>> &test_tilings_map);
  // sample shapes for trainset
  ge::Status SampleDataSet();
  // dump include files
  ge::Status DumpDependencyFiles();
  // training entrance
  ge::Status StartTrainingProcess();
  // dump input shapes(only for debug)
  void DumpShapes();
  ge::Status AddRange(Expr &input_var, json &train_range, std::vector<std::pair<Expr, std::tuple<int64_t, int64_t, int64_t>>> &train_vars_range,  std::pair<int64_t, int64_t> &range) const;
  ge::Status UpdateRange(ArgsManager &args_manager, std::vector<std::pair<Expr, std::tuple<int64_t, int64_t, int64_t>>> &train_vars_range);
  std::vector<ModelInfo> model_info_list_;
  std::string op_name_;
  std::string tiling_func_path_;
  bool debug_mode_{false};
  bool high_precision_{false};
  std::string config_path_;
  // key: tilingcaseid, value: trainingset
  std::map<uint64_t, std::vector<std::vector<uint64_t>>> tiling_case_2_trainset_;
};
void TrainTestSplit(const std::vector<std::vector<uint64_t>> &train_inputs, const std::vector<std::vector<uint64_t>> &output_tilings,
  std::pair<std::vector<std::vector<uint64_t>>, std::vector<std::vector<uint64_t>>> &train_set,
  std::pair<std::vector<std::vector<uint64_t>>, std::vector<std::vector<uint64_t>>> &test_set, double split_ratio);
void GetKnownDimSize(std::pair<int64_t, int64_t> &range, uint64_t &dim_size, uint64_t &min_val, uint64_t &max_val,
  uint32_t align);
ge::Status CalUpperBound(std::vector<std::pair<Expr, std::tuple<int64_t, int64_t, int64_t>>> &input_vars_range, uint64_t &upper_bound);
ge::Status ReadConfigJson(json &config_json, const std::string &config_path);
ge::Status GenTrainShapeRange(std::vector<std::pair<Expr, std::tuple<int64_t, int64_t, int64_t>>> &input_vars_range,
  uint64_t upper_bound, uint64_t &shape_range_size, std::vector<std::tuple<uint64_t, uint64_t, uint64_t>> &train_shapes_range);
}  // namespace att
#endif  // ATT_DECISION_TREE_GENERATOR_H_
