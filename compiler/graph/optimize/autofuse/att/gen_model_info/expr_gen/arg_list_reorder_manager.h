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

namespace att {
struct ArgInfo {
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
  SubAxis *axis;
  AttAxisPtr arg;
  vector<SubAxis *> regist_axis;
  bool is_input_tensor;
};

class ArgListReorderManager {
public:
  explicit ArgListReorderManager(const TuningSpacePtr &tuning_space) : tuning_space_(tuning_space) {}
  ~ArgListReorderManager() = default;
  void ReorderArgList(vector<AttAxisPtr> &arg_list);

private:
  uint32_t IsReduceOrBroadcastAxis(const AttAxisPtr &arg);
  bool IsRegistAxis(const AttAxisPtr &arg);
  bool IsInnerAxis(const AttAxisPtr &arg);
  bool ExistSubAxis(const vector<SubAxis *> &ori_sub_axes, const SubAxis *sub_axis);
  vector<SubAxis *> GetSubAxis(const AxesPriority &priority, const string &op_type);
  vector<SubAxis *> GetRegistAxis(const vector<string> &op_type_list);
  TensorPtr GetTensor(const vector<TensorPtr> &tensors, const int32_t tensor_idx);
  SubAxis *GetSubAxisFromTensor(const TensorPtr &tensor, int32_t axis_idx);
  ArgInfo CreateArgInfo(const ArgInfoParams &params, uint32_t tensor_idx, uint32_t axis_idx);
  void GetArgInfo(const vector<AttAxisPtr> &arg_list);
  void GenArgInfo(const vector<AttAxisPtr> &arg_list, const vector<SubAxis *> &regist_axis, bool is_input,
                  vector<ArgInfo> &arg_info_list);
  std::unordered_map<string, vector<pair<uint32_t, uint32_t>>> GetAxisArgInfo(const AttAxisPtr &arg,
                                                                              const vector<ArgInfo> &arg_info);
  vector<ge::expression::ExpressionPtr> GetAxisRepeats(const vector<TensorPtr> &tensors,
                                                       const vector<pair<uint32_t, uint32_t>> &axis_info);
  vector<ge::expression::ExpressionPtr> GetAxisStrides(const vector<TensorPtr> &tensors,
                                                       const vector<pair<uint32_t, uint32_t>> &axis_info);
  uint32_t AnalyzeAxis(const std::unordered_map<string, vector<pair<uint32_t, uint32_t>>> &arg_input,
                       const std::unordered_map<string, vector<pair<uint32_t, uint32_t>>> &arg_output);
  bool CheckRepeatEquality(const vector<ge::expression::ExpressionPtr> &repeat_input,
                           const vector<ge::expression::ExpressionPtr> &repeat_output);
  bool CheckReduceCondition(const vector<ge::expression::ExpressionPtr> &repeat_input,
                            const vector<ge::expression::ExpressionPtr> &stride_input,
                            const vector<ge::expression::ExpressionPtr> &repeat_output,
                            const vector<ge::expression::ExpressionPtr> &stride_output);
  bool CheckBroadcastCondition(const vector<ge::expression::ExpressionPtr> &repeat_input,
                               const vector<ge::expression::ExpressionPtr> &stride_input,
                               const vector<ge::expression::ExpressionPtr> &repeat_output,
                               const vector<ge::expression::ExpressionPtr> &stride_output);
  vector<AttAxisPtr> SortArgList(const vector<AttAxisPtr> &arg_list);
  map<uint32_t, vector<AttAxisPtr>> TopoSortAxis(const vector<AttAxisPtr> &arg_list);
  bool AxisCmp(AttAxisPtr &a, AttAxisPtr &b);
  uint32_t FindNodeIdx(const AttAxisPtr &arg);
  uint32_t FindDepth(const AttAxis *arg, uint32_t depth);
  vector<ArgInfo> arg_info_input_;
  vector<ArgInfo> arg_info_output_;
  TuningSpacePtr tuning_space_;
};
} // namespace att

#endif