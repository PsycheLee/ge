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
#ifndef EXPR_GEN_ARG_LIST_REORDER_MANAGER_H_
#define EXPR_GEN_ARG_LIST_REORDER_MANAGER_H_

#include <vector>
#include <unordered_map>
#include "parser/tuning_space.h"
#include "log.h"
#include "error_code.h"
#include "model_info.h"
#include "axes_priority_reg/axes_priority_reg.h"

using namespace std;
namespace att {
struct arg_info {
  AttAxisPtr axis;
  uint32_t node_idx;
  string node_name;
  uint32_t tensor_idx;
  uint32_t axis_idx;
  bool is_input_tensor;
  bool is_inner_axis;
  bool is_regist_axis; 
};
struct ArgInfoParams {
  NodeInfo node;
  TensorPtr tensor;
  SubAxisPtr axis;
  AttAxisPtr arg;
  vector<SubAxisPtr> regist_axis;
  bool is_input_tensor;
};
class ArgListReorderManager {
public: 
  explicit ArgListReorderManager(const TuningSpacePtr &tuning_space) : tuning_space_(tuning_space) {}
  ~ArgListReorderManager() = default;
  void ReorderArgList(vector<AttAxisPtr> &arg_list);
  
private:
  bool IsReduceOrBroadcastAxis(AttAxisPtr &arg);
  bool IsRegistAxis(AttAxisPtr &arg);
  bool IsInnerAxis(AttAxisPtr &arg);
  bool ExistSubAxis(vector<SubAxisPtr> &ori_sub_axes, SubAxisPtr &sub_axis);
  vector<SubAxisPtr> GetSubAxis(const AxesPriority &priority, const string &op_type);
  vector<SubAxisPtr> GetRegistAxis(vector<string> &op_type_list);
  TensorPtr GetTensor(const vector<TensorPtr> &tensors, int32_t tensor_idx);
  SubAxisPtr GetSubAxisFromTensor(const TensorPtr &tensor, int32_t axis_idx);
  arg_info CreateArgInfo(const ArgInfoParams &params, uint32_t tensor_idx, uint32_t axis_idx);
  void GetArgInfo(vector<AttAxisPtr> &arg_list);
  void GenArgInfo(const vector<AttAxisPtr> &arg_list, const vector<SubAxisPtr> &regist_axis, bool is_input, vector<arg_info> &arg_info_list);
  unordered_map<string, vector<pair<uint32_t, uint32_t>>> GetAxisArgInfo(AttAxisPtr &arg, const vector<arg_info> &arg_info);
  vector<ge::expression::ExpressionPtr> GetAxisRepeats(vector<TensorPtr> &tensors, const vector<pair<uint32_t, uint32_t>> &axis_info);
  vector<ge::expression::ExpressionPtr> GetAxisStrides(vector<TensorPtr> &tensors, const vector<pair<uint32_t, uint32_t>> &axis_info);
  bool AnalyzeAxis(const unordered_map<string, vector<pair<uint32_t, uint32_t>>> &arg_input, const unordered_map<string, vector<pair<uint32_t, uint32_t>>> &arg_output);
  bool CheckRepeatEquality(const vector<ge::expression::ExpressionPtr>& repeat_input, const vector<ge::expression::ExpressionPtr>& repeat_output);
  bool CheckReduceCondition(const vector<ge::expression::ExpressionPtr> &repeat_input, const vector<ge::expression::ExpressionPtr> &stride_input, const vector<ge::expression::ExpressionPtr> &repeat_output, const vector<ge::expression::ExpressionPtr> &stride_output);
  bool CheckBroadcastCondition(const vector<ge::expression::ExpressionPtr> &repeat_input, const vector<ge::expression::ExpressionPtr> &stride_input, const vector<ge::expression::ExpressionPtr> &repeat_output, const vector<ge::expression::ExpressionPtr> &stride_output);
  vector<AttAxisPtr> SortArgList(vector<AttAxisPtr> &arg_list);
  map<uint32_t, vector<AttAxisPtr>> TopoSortAxis(vector<AttAxisPtr> &arg_list);
  uint32_t FindNodeIdx(AttAxisPtr &arg);
  uint32_t FindDepth(AttAxisPtr &arg, uint32_t depth);
  vector<arg_info> arg_info_input_;
  vector<arg_info> arg_info_output_;
  TuningSpacePtr tuning_space_;
};
} // namespace att

#endif