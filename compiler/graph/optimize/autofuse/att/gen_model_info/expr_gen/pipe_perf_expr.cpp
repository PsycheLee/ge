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

#include "pipe_perf_expr.h"
#include <unordered_set>
#include "arg_list_manager.h"
#include "log.h"

namespace att {
Status PipePerfExpr::GetTensorShapes(const NodeInfo &node, std::vector<TensorShapeInfo> &input_dims,
                                     std::vector<TensorShapeInfo> &output_dims) {
  auto get_tensor_shapes = [this](const std::vector<TensorPtr> &tensors) {
    std::vector<TensorShapeInfo> tensor_shapes;
    for (const auto &tensor: tensors) {
      TensorShapeInfo tensor_shape;
      size_t dim_num = tensor->repeat.size();
      for (int32_t i = dim_num - 1; i >= 0; i--) {
        if (!tensor->loop_info[i]) {
          continue;
        }
        if (tensor->orig_idx[i] == (i - static_cast<int32_t>(dim_num))) {
          tensor_shape.dims.insert(tensor_shape.dims.begin(), GetTensorSize(tensor->repeat[i]));
        } else {
          tensor_shape.dims[tensor->orig_idx[i] + tensor_shape.dims.size()] = Mul(
            tensor_shape.dims[tensor->orig_idx[i] + tensor_shape.dims.size()],
            GetTensorSize(tensor->repeat[i]));
        }
      }
      tensor_shape.data_type = tensor->data_type;
      tensor_shape.loc = tensor->loc;
      tensor_shape.data_type_size = tensor->data_type_size;
      tensor_shapes.emplace_back(tensor_shape);
    }
    return tensor_shapes;
  };
  input_dims = get_tensor_shapes(node.inputs);
  output_dims = get_tensor_shapes(node.outputs);
  return SUCCESS;
}

Expr PipePerfExpr::GetTensorSize(SizeInfo &size_info) {
  Expr tensor_size_expr = IntImm(1U);
  Expr cur_var;
  if (size_info.nums.size() == 0U) {
    tensor_size_expr = IntImm(1U);
  } else {
    for (auto &num : size_info.nums) {
      cur_var = ArgListManager::GetInstance().GetArgExpr(num);
      if (cur_var == nullptr) {
        cur_var = Var(num);
        ArgListManager::GetInstance().SetArgExpr(num, cur_var);
      }
      tensor_size_expr = Mul(tensor_size_expr, cur_var);
    }
  }
  for (auto &den : size_info.dens) {
    cur_var = ArgListManager::GetInstance().GetArgExpr(den);
    if (cur_var == nullptr) {
      cur_var = Var(den);
      ArgListManager::GetInstance().SetArgExpr(den, cur_var);
    }
    tensor_size_expr = Div(tensor_size_expr, cur_var);
  }
  return tensor_size_expr;
}

Status PipePerfExpr::GetNodePerf(const NodeInfo &node, std::map<PipeType, Expr> &node_perf) {
  const auto &node_type = node.node_type;
  std::vector<TensorShapeInfo> inputs;
  std::vector<TensorShapeInfo> outputs;
  ATT_CHK_STATUS_RET(GetTensorShapes(node, inputs, outputs), "Get tensor shape failed!");
  auto perf_func = EvalCosts::Instance().GetFunc(node_type);
  ATT_CHECK_NOTNULL(perf_func, "Get node type [%s] perf func failed.", node_type.c_str());
  std::map<HardwareDef, Expr> left_space;
  node_perf = perf_func(node_type, inputs, outputs, left_space);
  return SUCCESS;
}

Status PipePerfExpr::GetNodePerfWithL2(const NodeInfo &node, std::map<PipeType, Expr> &node_perf,
                                       std::map<uint32_t, HardwareDef> &buffer_map) {
  const auto &node_type = node.node_type;
  std::vector<TensorShapeInfo> inputs;
  std::vector<TensorShapeInfo> outputs;
  ATT_CHK_STATUS_RET(GetTensorShapes(node, inputs, outputs), "Get tensor shape failed!");
  for (size_t i = 0U; i < inputs.size(); i++) {
    if (buffer_map.find(i) != buffer_map.end()) {
      HardwareDef loc = buffer_map[i];
      inputs[i].loc = loc;
    }
  }
  for (size_t i = 0U; i < outputs.size(); i++) {
    outputs[i].loc = HardwareDef::L2;
  }
  auto perf_func = EvalCosts::Instance().GetFunc(node_type);
  ATT_CHECK_NOTNULL(perf_func, "Get node type [%s] perf func failed.", node_type.c_str());
  std::map<HardwareDef, Expr> left_space;
  node_perf = perf_func(node_type, inputs, outputs, left_space);
  return SUCCESS;
}

// 如果node类型是data且输入tensor是gm，此时如果tensor有stride==0情况就认为数据来源是L2, broadcast场景
bool PipePerfExpr::CheckInputL2ApiNodes(const NodeInfo &node, std::vector<TensorPtr> &l2_inputs,
                                        std::map<uint32_t, uint32_t> &tensor_ids) {
#if OPEN_L2_PERF
  uint32_t idx = 0U;

  ATTLOGD("Check node[%s] input is l2.", node.name.c_str());
  for (size_t i = 0U; i < node.inputs.size(); i++) {
    auto input_tensor = node.inputs[i];
    ATTLOGD("Input tensor is [%s].", input_tensor->name.c_str());
    if (input_tensor->loc == HardwareDef::GM) {
      auto node_type = input_tensor->node_type;
      ATTLOGD("Owner node type is [%s].", node_type.c_str());
      if (node_type != kNodeData) {
        continue;
      }
      for (auto &stride_info : input_tensor->ori_stride) {
        if (stride_info.is_zero) {
          tensor_ids[idx++] = i;
          l2_inputs.emplace_back(input_tensor);
          break;
        }
      }
    }
  }
  if (l2_inputs.size() == 0U) {
    return false;
  }
  return true;
#else
  return false;
#endif
}

Status PipePerfExpr::GetNodeExeTime(const NodeInfo &node, Expr &exe_time) {
  exe_time = IntImm(1U);
  for (auto &loop_axis : node.loop_axes) {
    exe_time = Mul(exe_time, loop_axis->repeat.GetSize());
  }
  ATT_CHECK_NOTNULL(exe_time, "Get node exe times expr failed.");
  ArgListManager::GetInstance().SetArgExpr(node.name, exe_time);
  return SUCCESS;
}

#if OPEN_L2_PERF
Status PipePerfExpr::GetTensorRange(std::vector<std::unordered_map<uint32_t, TensorRange>> &input_tensor_range,
                                    const NodeInfo &node, std::vector<TensorPtr> &l2_inputs) {
  for (auto input_tensor : l2_inputs) {
    std::unordered_map<uint32_t, TensorRange> gm_l2_map;
    TensorRange ori_tensor_range;
    TensorRange tensor_range;
    Coordinates ori_coordinate;
    Coordinates coordinate;
    for(uint32_t i = 0U; i < input_tensor->ori_stride.size(); i++) {
      DimRange ori_dim_range;
      DimRange dim_range;
      if (!input_tensor->ori_stride[i].is_zero) {
        auto dim_info = input_tensor->ori_dim_info[i];
        auto repeat_info = input_tensor->ori_repeat[i];
        dim_range.lower_bound = IntImm(0U);
        ATT_CHECK_NOTNULL(dim_range.lower_bound, "Create expr failed.");
        dim_range.upper_bound = repeat_info.GetSize();
        ATT_CHECK_NOTNULL(dim_range.upper_bound, "Create expr failed.");
        coordinate.emplace_back(dim_range);
        ori_coordinate.emplace_back(dim_range);
        continue;
      }
      dim_range.lower_bound = IntImm(0U);
      dim_range.upper_bound = IntImm(1U);
      ATT_CHECK_NOTNULL(dim_range.lower_bound, "Create expr failed.");
      ATT_CHECK_NOTNULL(dim_range.upper_bound, "Create expr failed.");
      auto dim_info = input_tensor->ori_dim_info[i];
      auto repeat_info = input_tensor->ori_repeat[i];
      auto axis_name = dim_info->name;
      // 如果stride==0计算性能是需要考虑dim repeat范围
      for (auto &output_tensor : node.outputs) {
        for (uint32_t j = 0U; j < output_tensor->ori_stride.size(); j++) {
          if (output_tensor->ori_dim_info[j]->name == axis_name) {
            ori_dim_range.lower_bound = IntImm(0U);
            ATT_CHECK_NOTNULL(ori_dim_range.lower_bound, "Create expr failed.");
            ori_dim_range.upper_bound = output_tensor->ori_repeat[j].GetSize();
            ATT_CHECK_NOTNULL(ori_dim_range.upper_bound, "Create expr failed.");
            break;
          }
        }
      }
      coordinate.emplace_back(dim_range);
      ori_coordinate.emplace_back(ori_dim_range);
    }
    tensor_range.emplace_back(coordinate);
    ori_tensor_range.emplace_back(ori_coordinate);
    auto diff_tensor_range = SetOperation::Diff(ori_tensor_range, tensor_range);
    TensorRangePrint(ori_tensor_range, "Total Tensor");
    TensorRangePrint(tensor_range, "Gm Tensor");
    TensorRangePrint(diff_tensor_range, "L2 Tensor");
    gm_l2_map[0] = tensor_range;
    gm_l2_map[1] = diff_tensor_range;
    input_tensor_range.emplace_back(gm_l2_map);
  }
  return SUCCESS;
}

Status PipePerfExpr::GetL2PerfExpr(std::map<PipeType, Expr> &pipe_costs, const NodeInfo &node,
                                   std::vector<TensorPtr> &l2_inputs, std::map<uint32_t, uint32_t> &tensor_ids) {
  std::vector<std::unordered_map<uint32_t, TensorRange>> input_tensor_range;
  ATT_CHK_STATUS_RET(GetTensorRange(input_tensor_range, node, l2_inputs),
                     "Get node [%s] tensor range failed.", node.name.c_str());
  std::vector<std::vector<uint32_t>> seq;
  for (auto &map : input_tensor_range) {
    std::vector<uint32_t> num;
    for (auto &iter : map) {
      num.push_back(iter.first);
    }
    seq.push_back(num);
  }
  std::vector<std::vector<uint32_t>> product_res;
  std::vector<uint32_t> product_tmp;
  SetOperation::ProductImplement(seq, product_res, 0U, product_tmp);

  for (size_t k = 0U; k < product_res.size(); k++) {
    std::vector<uint32_t> comb = product_res[k];
    TensorRange intersection_range;
    std::map<uint32_t, HardwareDef> buffer_map;
    for (uint32_t idx = 0U; idx < comb.size(); idx++) {
      uint32_t seq_idx = comb[idx];
      if (seq_idx == 0U) {
        buffer_map[tensor_ids[idx]] = HardwareDef::GM;
      } else {
        buffer_map[tensor_ids[idx]] = HardwareDef::L2;
      }
      auto tensor_range = input_tensor_range[idx][seq_idx];
      if (idx == 0U) {
        intersection_range = tensor_range;
      } else {
        intersection_range = SetOperation::Intersection(intersection_range, tensor_range);
      }
    }

    Expr node_exe_times = SetOperation::SetComputation(intersection_range);
    TensorRangePrint(intersection_range, "Intersection range");
    ATT_CHECK_NOTNULL(node_exe_times, "Create node exe times expr failed.");
    ATTLOGD("Get node [%s] exe times [%s]", node.name.c_str(), node_exe_times->Str().c_str());
    std::map<PipeType, Expr> node_perf;
    ATT_CHK_STATUS_RET(GetNodePerfWithL2(node, node_perf, buffer_map),
                       "Get node [%s] perf failed.", node.name.c_str());
    for (auto &pipe_cost : node_perf) {
      ATT_CHECK_NOTNULL(pipe_cost.second, "Get node perf expr failed.");
      ATTLOGD("Get node [%s] perf times [%s]", node.name.c_str(), pipe_cost.second->Str().c_str());
      auto node_total_perf = att::Mul(node_exe_times, pipe_cost.second);
      ATT_CHECK_NOTNULL(node_total_perf, "Create node total perf expr failed.");
      auto iter = pipe_costs.find(pipe_cost.first);
      if (iter == pipe_costs.end()) {
        pipe_costs[pipe_cost.first] = node_total_perf;
      } else {
        pipe_costs[pipe_cost.first] = att::Add(pipe_costs[pipe_cost.first], node_total_perf);
      }
    }
  }
  return SUCCESS;
}
#endif

void PipePerfExpr::TensorRangePrint(TensorRange &tensor_range, const string &name) {
  std::stringstream ss;
  ss << name << std::endl;
  for (auto range : tensor_range) {
    ss << "[";
    for (auto dim : range) {
      ss << "[" << dim.lower_bound << ", " << dim.upper_bound << "]" << ",";
    }
    ss << "]";
  }
  ATTLOGD("%s", ss.str().c_str());
}

Status PipePerfExpr::GetPerfExpr(std::map<PipeType, Expr> &pipe_costs) {
  std::unordered_set<std::string> skip_node_types = {kNodeData, kNodeWorkspace, kNodeOutput, kNodeTbufData};
  for (const auto &node : tuning_space_->node_infos) {
    // 跳过不算pipe性能的node
    if (skip_node_types.count(node.node_type) != 0U) {
      continue;
    }
    std::vector<TensorPtr> l2_inputs; // 涉及L2的tensor
    std::map<uint32_t, uint32_t> tensor_ids; // stride==0的index
    bool is_input_from_l2 = CheckInputL2ApiNodes(node, l2_inputs, tensor_ids);
    if (is_input_from_l2) {
#if OPEN_L2_PERF
      ATT_CHK_STATUS_RET(GetL2PerfExpr(pipe_costs, node, l2_inputs, tensor_ids),
                         "Get node [%s] l2 perf failed.", node.name.c_str());
#else
      return SUCCESS;
#endif
    } else {
      Expr node_exe_times;
      ATT_CHK_STATUS_RET(GetNodeExeTime(node, node_exe_times),
                         "Get node [%s] exec times failed.", node.name.c_str());
      ATTLOGD("Get node [%s] exe times [%s]", node.name.c_str(), node_exe_times->Str().c_str());
      std::map<PipeType, Expr> node_perf;
      ATT_CHK_STATUS_RET(GetNodePerf(node, node_perf),
                         "Get node [%s] perf failed.", node.name.c_str());
      for (auto &pipe_cost : node_perf) {
        ATT_CHECK_NOTNULL(pipe_cost.second, "Get node total perf expr failed.");
        ATTLOGD("Get node [%s] perf times [%s]", node.name.c_str(), pipe_cost.second->Str().c_str());
        auto node_total_perf = att::Mul(node_exe_times, pipe_cost.second);
        ATT_CHECK_NOTNULL(node_total_perf, "Create node total perf expr failed.");
        auto iter = pipe_costs.find(pipe_cost.first);
        if (iter == pipe_costs.end()) {
          pipe_costs[pipe_cost.first] = node_total_perf;
        } else {
          pipe_costs[pipe_cost.first] = att::Add(pipe_costs[pipe_cost.first], node_total_perf);
        }
      }
    }
  }
  return SUCCESS;
}

}  // namespace att


