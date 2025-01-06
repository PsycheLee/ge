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

#include "arg_list_reorder_manager.h"
namespace att {
const auto ONE = ge::expression::Expression::CreateExpression(1, "ONE");
const auto ZERO = ge::expression::Expression::CreateExpression(0, "ZERO");

ArgInfo ArgListReorderManager::CreateArgInfo(const ArgInfoParams &params, uint32_t tensor_idx, uint32_t axis_idx) {
  ArgInfo info;
  info.node_idx = AxesPriorityReg::Instance().GetNodePriority(params.node.node_type);
  info.node_name = params.node.name;
  info.axis = params.arg;
  info.tensor_idx = tensor_idx;
  info.axis_idx = axis_idx;
  info.is_input_tensor = params.is_input_tensor;
  if (params.tensor->dim_info.back() == params.axis) {
    info.is_inner_axis = true;
  } else {
    info.is_inner_axis = false;
  }
  bool is_regist_axis = false;
  for (const auto &regist_axis : params.regist_axis) {
    if (regist_axis->name == params.arg->name) {
      is_regist_axis = true;
    }
  }
  info.is_regist_axis = is_regist_axis;
  return info;
}

//获取所有注册轴
vector<SubAxisPtr> ArgListReorderManager::GetRegistAxis(const vector<string> &op_type_list) {
  vector<SubAxisPtr> regist_axis;
  vector<SubAxisPtr> regist_axis_pure;
  for (const auto &op_type : op_type_list) {
    auto priority = AxesPriorityReg::Instance().GetAxesPriority(op_type);
    auto sub_axis = GetSubAxis(priority, op_type);
    regist_axis.insert(regist_axis.end(), sub_axis.begin(), sub_axis.end());
  }
  for (const auto &axis : regist_axis) {
    if (!ExistSubAxis(regist_axis_pure, axis)) {
      regist_axis_pure.emplace_back(axis);
    }
  }
  return regist_axis_pure;
}

void ArgListReorderManager::GenArgInfo(const vector<AttAxisPtr> &arg_list, const vector<SubAxisPtr> &regist_axis, bool is_input, vector<ArgInfo> &arg_info_list) {
  std::unordered_map<string, AttAxisPtr> arg_map;
  for (const auto &arg : arg_list) {
    arg_map[arg->name] = arg;
  }
  std::vector<std::string> regist_nodes = AxesPriorityReg::Instance().GetOpTypeList();
  std::unordered_set<string> regist_nodes_set(regist_nodes.begin(), regist_nodes.end());
  for (const auto &node : tuning_space_->node_infos) {
    if (regist_nodes_set.find(node.node_type) == regist_nodes_set.end()) {
      continue;
    }
    uint32_t tensor_idx = 0U;
    const auto &tensors = is_input ? node.inputs : node.outputs;
    for (const auto &tensor : tensors) {
      uint32_t axis_idx = 0U;
      for (const auto &axis : tensor->dim_info) {
        auto it = arg_map.find(axis->name);
        if (it != arg_map.end()) {
          ArgInfoParams params;
          params.node = node;
          params.tensor = tensor;
          params.axis = axis;
          params.arg = it->second;
          params.regist_axis = regist_axis;
          params.is_input_tensor = is_input;
          ArgInfo info = CreateArgInfo(params, tensor_idx, axis_idx);
          arg_info_list.emplace_back(info);
        }
        axis_idx++;
      }
      tensor_idx++;
    }
  }
}

//获取轴排序需要的轴的信息(从tuning space中获取)
void ArgListReorderManager::GetArgInfo(const vector<AttAxisPtr> &arg_list) {
  auto op_type_list = AxesPriorityReg::Instance().GetOpTypeList();
  //注册轴列表
  vector<SubAxisPtr> regist_axis = GetRegistAxis(op_type_list);
  //生成ArgInfo信息
  GenArgInfo(arg_list, regist_axis, true, arg_info_input_);
  GenArgInfo(arg_list, regist_axis, false, arg_info_output_);
}

TensorPtr ArgListReorderManager::GetTensor(const vector<TensorPtr> &tensors, int32_t tensor_idx) {
  int32_t size = tensors.size();
  if (tensor_idx == -1) {
    return size > 0 ?  tensors[size-1] : nullptr;
  } else if ((tensor_idx >= 0) && (tensor_idx < size)) {
    return tensors[tensor_idx];
  }
  return nullptr;
}

SubAxisPtr ArgListReorderManager::GetSubAxisFromTensor(const TensorPtr &tensor, int32_t axis_idx) {
  auto dims = tensor->dim_info;
  int32_t dim_size = dims.size();
  if (axis_idx == -1) {
    return dim_size > 0 ? dims[dim_size-1] : nullptr;
  } else if ((axis_idx >= 0) && (axis_idx < dim_size)) {
    return dims[axis_idx];
  }
  return nullptr;
}

//获取某一node的所有注册轴
vector<SubAxisPtr> ArgListReorderManager::GetSubAxis(const AxesPriority &priority, const string &op_type) {
  vector<SubAxisPtr> sub_axes;
  for (const auto &node : tuning_space_->node_infos) {
    if (node.node_type == op_type) {
      for (const auto &axis : priority) {
        bool is_input = std::get<0>(axis);
        int32_t tensor_idx = std::get<1>(axis);
        int32_t axis_idx = std::get<2>(axis);
        SubAxisPtr sub_axis = nullptr;
        TensorPtr tensor = GetTensor(is_input ? node.inputs : node.outputs, tensor_idx);
        if (tensor) {
          sub_axis = GetSubAxisFromTensor(tensor, axis_idx);
        }
        if (sub_axis && !ExistSubAxis(sub_axes, sub_axis)) {
          sub_axes.emplace_back(sub_axis);
        }
      }
    }
  }
  return sub_axes;
}

//判断轴指针是否已存在
bool ArgListReorderManager::ExistSubAxis(const vector<SubAxisPtr> &ori_sub_axes, const SubAxisPtr &sub_axis) {
  for (const auto &axis : ori_sub_axes) {
    if (sub_axis->name == axis->name) {
      return true;
    }
  }
  return false;
}

//获取轴在tensor中的位置信息 ：node_name tensor_idx axis_idx
std::unordered_map<string, vector<pair<uint32_t, uint32_t>>> ArgListReorderManager::GetAxisArgInfo(const AttAxisPtr &arg, const vector<ArgInfo> &arg_info) {
  std::unordered_map<string, vector<pair<uint32_t, uint32_t>>> axis_arg_info;
  for (const auto &arg_info_ : arg_info) {
    if (arg == arg_info_.axis) {
      axis_arg_info[arg_info_.node_name].emplace_back(std::make_pair(arg_info_.tensor_idx, arg_info_.axis_idx));
    }
  }
  return axis_arg_info;
}

uint32_t ArgListReorderManager::AnalyzeAxis(const std::unordered_map<string, vector<pair<uint32_t, uint32_t>>> &arg_input, const std::unordered_map<string, vector<pair<uint32_t, uint32_t>>> &arg_output) {
  bool isReduce = false;
  bool isBroadcast = false;
  //新增判断reduce轴和broadcast轴逻辑
  for (const auto &arg_input_ : arg_input) {
    if (arg_output.find(arg_input_.first) == arg_output.end()) {
      return true;
    }
  }
  for (const auto &arg_output_ : arg_output) {
    if (arg_input.find(arg_output_.first) == arg_input.end()) {
      return true;
    }
  }
  //遍历所有的node, 只要在任何一个node中是reduce轴，则该轴是reduce轴
  for (const auto &arg_input_ : arg_input) {
    for (const auto &node : tuning_space_->node_infos) {
      if (arg_input_.first == node.name) {
        auto repeat_input = GetAxisRepeats(node.inputs, arg_input_.second);
        auto stride_input = GetAxisStrides(node.inputs, arg_input_.second);
        auto repeat_output = GetAxisRepeats(node.outputs, arg_output.at(node.name));
        auto stride_output = GetAxisStrides(node.outputs, arg_output.at(node.name));
        isReduce = CheckReduceCondition(repeat_input, stride_input, repeat_output, stride_output);
        isBroadcast = CheckBroadcastCondition(repeat_input, stride_input, repeat_output, stride_output);
      }
    }
  }
  if (isReduce) {
    return 1U;
  } else if (isBroadcast) {
    return 2U;
  }
  return 0U;
}

vector<ge::expression::ExpressionPtr> ArgListReorderManager::GetAxisRepeats(const vector<TensorPtr> &tensors, const vector<pair<uint32_t, uint32_t>> &axis_info) {
  vector<ge::expression::ExpressionPtr> repeats;
  for (const auto &axis_info_ : axis_info) {
    auto tensor = tensors[axis_info_.first];
    if (tensor != nullptr) {
      repeats.emplace_back(tensor->repeat[axis_info_.second]);
    }
  }
  return repeats;
}

vector<ge::expression::ExpressionPtr> ArgListReorderManager::GetAxisStrides(const vector<TensorPtr> &tensors, const vector<pair<uint32_t, uint32_t>> &axis_info) {
  vector<ge::expression::ExpressionPtr> strides;
  for (const auto &axis_info_ : axis_info) {
    auto tensor = tensors[axis_info_.first];
    if (tensor != nullptr) {
      strides.emplace_back(tensor->stride[axis_info_.second]);
    }
  }
  return strides;
}

bool ArgListReorderManager::CheckRepeatEquality(const vector<ge::expression::ExpressionPtr>& repeat_input, const vector<ge::expression::ExpressionPtr>& repeat_output) {
  if (repeat_input.empty() || repeat_output.empty()) {
    return false;
  }
  vector<ge::expression::ExpressionPtr> repeat_input_output;
  repeat_input_output.insert(repeat_input_output.end(), repeat_input.begin(), repeat_input.end());
  repeat_input_output.insert(repeat_input_output.end(), repeat_output.begin(), repeat_output.end());
  for (const auto &repeat_ : repeat_input_output) {
    if (repeat_ != repeat_input[0]) {
      return false;
    }
  }
  return true;
}

bool ArgListReorderManager::CheckReduceCondition(const vector<ge::expression::ExpressionPtr> &repeat_input, const vector<ge::expression::ExpressionPtr> &stride_input, const vector<ge::expression::ExpressionPtr> &repeat_output, const vector<ge::expression::ExpressionPtr> &stride_output) {
  bool flag_repeat_reduce_input = false;
  for (const auto &repeat_input_ : repeat_input) {
    if (repeat_input_ != ONE) {
      flag_repeat_reduce_input = true;
    }
  }
  bool flag_repeat_reduce_output = false;
  for (const auto &repeat_output_ : repeat_output) {
    if (repeat_output_ == ONE) {
      flag_repeat_reduce_output = true;
    }
  }
  bool flag_stride_reduce_input = false;
  for (const auto &stride_input_ : stride_input) {
    if (stride_input_ != ZERO) {
      flag_stride_reduce_input = true;
    }
  }
  bool flag_stride_reduce_output = false;
  for (const auto &stride_output_ : stride_output) {
    if (stride_output_ == ZERO) {
      flag_stride_reduce_output = true;
    }
  }
  bool flag_input_output_repeat_equal = CheckRepeatEquality(repeat_input, repeat_output);
  if ((flag_repeat_reduce_input && flag_repeat_reduce_output) || (flag_stride_reduce_input && flag_stride_reduce_output && flag_input_output_repeat_equal)) {
    return true;
  }
  return false;
}

bool ArgListReorderManager::CheckBroadcastCondition(const vector<ge::expression::ExpressionPtr> &repeat_input, const vector<ge::expression::ExpressionPtr> &stride_input, const vector<ge::expression::ExpressionPtr> &repeat_output, const vector<ge::expression::ExpressionPtr> &stride_output) {
  bool flag_repeat_broadcast_input = false;
  for (const auto &repeat_input_ : repeat_input) {
    if (repeat_input_ == ONE) {
      flag_repeat_broadcast_input = true;
    }
  }
  bool flag_repeat_broadcast_output = false;
  for (const auto &repeat_output_ : repeat_output) {
    if (repeat_output_ != ONE) {
      flag_repeat_broadcast_output = true;
    }
  }
  bool flag_stride_broadcast_input = false;
  for (const auto &stride_input_ : stride_input) {
    if (stride_input_ == ZERO) {
      flag_stride_broadcast_input = true;
    }
  }
  bool flag_stride_broadcast_output = false;
  for (const auto &stride_output_ : stride_output) {
    if (stride_output_ != ZERO) {
      flag_stride_broadcast_output = true;
    }
  }
  bool flag_input_output_repeat_equal = CheckRepeatEquality(repeat_input, repeat_output);
  return (flag_repeat_broadcast_input && flag_repeat_broadcast_output) || (flag_stride_broadcast_input && flag_stride_broadcast_output && flag_input_output_repeat_equal);
}

//判断是否为reduce轴或broadcast轴 1表示reduce轴 2表示broadcast轴 0表示非reduce轴且非broadcast轴
uint32_t ArgListReorderManager::IsReduceOrBroadcastAxis(const AttAxisPtr &arg) {
  auto arg_input = GetAxisArgInfo(arg, arg_info_input_);
  auto arg_output = GetAxisArgInfo(arg, arg_info_output_);
  return AnalyzeAxis(arg_input, arg_output);
}

//判断是否为注册轴
bool ArgListReorderManager::IsRegistAxis(const AttAxisPtr &arg) {
  vector<ArgInfo> arg_info = arg_info_input_;
  for (const auto &arg_info_ : arg_info) {
    if (arg_info_.axis->name == arg->name) {
      if (arg_info_.is_regist_axis) {
        return true;
      }
    }
  }
  return false;
}

//判断是否为最内轴：每个tensor里的最后一个为最内轴
bool ArgListReorderManager::IsInnerAxis(const AttAxisPtr &arg) {
  vector<ArgInfo> arg_info = arg_info_input_;
  arg_info.insert(arg_info.end(), arg_info_output_.begin(), arg_info_output_.end());
  for (const auto &arg_info_ : arg_info) {
    if (arg_info_.axis->name == arg->name) {
      if (arg_info_.is_inner_axis) {
        return true;
      }
    }
  }
  return false;
}

//获取某个轴对应的最高优先级节点idx
uint32_t ArgListReorderManager::FindNodeIdx(const AttAxisPtr &arg) {
  uint32_t min_idx = UINT32_MAX;
  for (const auto &arg_info : arg_info_input_) {
    if (arg_info.axis->name == arg->name) {
        min_idx = std::min(min_idx, arg_info.node_idx);
    }
  }
  for (const auto &arg_info : arg_info_output_) {
    if (arg_info.axis->name == arg->name) {
        min_idx = std::min(min_idx, arg_info.node_idx);
    }
  }
  return min_idx;
}

uint32_t ArgListReorderManager::FindDepth(const AttAxisPtr &arg, uint32_t depth) {
  if (arg->from_axis.empty()) {
    return depth;
  } else {
    depth += 1;
    vector<uint32_t> depths;
    for (const auto &axis : arg->from_axis) {
      uint32_t temp_depth = FindDepth(axis, depth);
      depths.emplace_back(temp_depth);
    }
    sort(depths.begin(), depths.end());
    return depths[0];
  }
}

//拓扑排序，求出每个轴的深度值，并添加到ArgInfo中
map<uint32_t, vector<AttAxisPtr>> ArgListReorderManager::TopoSortAxis(const vector<AttAxisPtr> &arg_list) {
  map<uint32_t, vector<AttAxisPtr>> AxisDepthMap;
  for (const auto &arg : arg_list) {
    uint32_t depth = FindDepth(arg, 0U);
    AxisDepthMap[depth].emplace_back(arg);
  }
  return AxisDepthMap;
}

bool ArgListReorderManager::AxisCmp(AttAxisPtr &a, AttAxisPtr &b) {
  //第二优先级
  if ((IsReduceOrBroadcastAxis(a) || IsRegistAxis(a)) && (!IsReduceOrBroadcastAxis(b) && !IsRegistAxis(b))) {
    ATTLOGI("[%s] is spacial axis and [%s] is not special axis, so [%s] > [%s]", a->name.c_str(), b->name.c_str(), a->name.c_str(), b->name.c_str());
    return true;
  } else if ((IsReduceOrBroadcastAxis(b) || IsRegistAxis(b)) && (!IsReduceOrBroadcastAxis(a) && !IsRegistAxis(a))) {
    ATTLOGI("[%s] is spacial axis and [%s] is not special axis, so [%s] > [%s]", b->name.c_str(), a->name.c_str(), b->name.c_str(), a->name.c_str());
    return false;
  } else if ((IsReduceOrBroadcastAxis(a) == 1U) && (IsReduceOrBroadcastAxis(b) == 2U)) {
    ATTLOGI("[%s] is reduce axis and [%s] is broadcast axis, so [%s] > [%s]", a->name.c_str(), b->name.c_str(), a->name.c_str(), b->name.c_str());
    return true;
  } else if ((IsReduceOrBroadcastAxis(b) == 1U) && (IsReduceOrBroadcastAxis(a) == 2U)) {
    ATTLOGI("[%s] is reduce axis and [%s] is broadcast axis, so [%s] > [%s]", b->name.c_str(), a->name.c_str(), b->name.c_str(), a->name.c_str());
    return false;
  }
  //第三优先级
  else if (IsInnerAxis(a) && !IsInnerAxis(b)) {
    ATTLOGI("[%s] is inner axis and [%s] is not inner axis, so [%s] > [%s]", a->name.c_str(), b->name.c_str(), a->name.c_str(), b->name.c_str());
    return true;
  } else if (IsInnerAxis(b) && !IsInnerAxis(a)) {
    ATTLOGI("[%s] is inner axis and [%s] is not inner axis, so [%s] > [%s]", b->name.c_str(), a->name.c_str(), b->name.c_str(), a->name.c_str());
    return false;
  }
  //第四优先级
  else if (FindNodeIdx(a) < FindNodeIdx(b)) {
    ATTLOGI("the node priority of [%s] is higher than the node priority of [%s], so [%s] > [%s]", a->name.c_str(), b->name.c_str(), a->name.c_str(), b->name.c_str());
    return true;
  } else if (FindNodeIdx(b) < FindNodeIdx(a)) {
    ATTLOGI("the node priority of [%s] is higher than the node priority of [%s], so [%s] > [%s]", b->name.c_str(), a->name.c_str(), b->name.c_str(), a->name.c_str());
    return false;
  } else {
    ATTLOGI("the node priority of [%s] is equal than the priority of [%s]", a->name.c_str(), b->name.c_str());
    return a == b;
  }
}

//轴排序函数-将有对应注册node的轴排序
vector<AttAxisPtr> ArgListReorderManager::SortArgList(const vector<AttAxisPtr> &arg_list) {
  //拓扑排序
  map<uint32_t, vector<AttAxisPtr>> AxisDepthMap = TopoSortAxis(arg_list);
  vector<AttAxisPtr> res;
  //根据轴的深度对轴进行分组排序
  for (auto &pair : AxisDepthMap) {
    sort(pair.second.begin(), pair.second.end(), [this](AttAxisPtr &a, AttAxisPtr &b) {
      return AxisCmp(a, b);
    });
    res.insert(res.end(), pair.second.begin(), pair.second.end());
  }
  return res;
}

//入口函数
void ArgListReorderManager::ReorderArgList(vector<AttAxisPtr> &arg_list) {
  GetArgInfo(arg_list);
  //将有对应注册node的轴和没有对应注册node的轴分开
  vector<AttAxisPtr> regist_node_arglist;
  vector<AttAxisPtr> unregist_node_arglist;
  for (const auto &arg : arg_list) {
    bool flag = false;
    for (const auto &arg_info : arg_info_input_) {
      if (arg == arg_info.axis) {
        regist_node_arglist.emplace_back(arg);
        flag = true;
        break;
      }
    }
    if (!flag) {
      unregist_node_arglist.emplace_back(arg);
    }
  }
  regist_node_arglist = SortArgList(regist_node_arglist);
  //将没有对应node的轴添加在有对应node的轴的后面
  regist_node_arglist.insert(regist_node_arglist.end(), unregist_node_arglist.begin(), unregist_node_arglist.end());
  arg_list = regist_node_arglist;
}
} // namespace att