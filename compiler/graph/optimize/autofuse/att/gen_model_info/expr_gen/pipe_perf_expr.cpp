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
#include <queue>
#include "arg_list_manager.h"
#include "common/checker.h"
#include "common/ge_common/util.h"

namespace att {
namespace {
const Expr kVecheadcost = CreateExpr(37.37f);
const Expr kMte2PipeHeadcost = CreateExpr(1305.67f);
const Expr kMte3PipeHeadcost = CreateExpr(497.36f);
void UpdateDim(const std::vector<Expr> &stride, std::vector<Expr> &dims) {
  for (size_t i = stride.size() - 1UL; i >= 1UL; --i) {
    if (stride[i] == 0) {
      continue;
    }
    size_t cur = i - 1UL;
    while (cur >= 1UL && stride[cur] == 0) {
      --cur;
    }
    if (stride[cur] != 0) {
      dims[i] = stride[cur];
    }
    break;
  }
}

ge::Status UpdatePerfRes(const NodeInfo &node, const PerfOutputInfo &perf_res, std::map<PipeType, Expr> &node_perf, std::map<Expr, TenaryOp, ExprCmp> &tenary_ops) {
  for (const auto &pair : perf_res.tenary_ops) {
    tenary_ops[pair.first] = pair.second;
  }
  for (const auto &pair : perf_res.pipe_res) {
    node_perf[pair.first] = pair.second;
    std::string perf_name = node.node_ptr->GetName() + "_" + PipeType2Str.at(pair.first) + "_perf";
    Expr perf_expr = CreateExpr(perf_name.c_str());
    auto iter = perf_res.tenary_ops.find(pair.second);
    if (iter != perf_res.tenary_ops.end()) {
      tenary_ops[perf_expr] = iter->second;
    } else {
      tenary_ops[perf_expr] = TenaryOp(pair.second);
    }
    tenary_ops[perf_expr].SetVariable(perf_expr);
  }
  return ge::SUCCESS;
}
}

ge::Status GetTensorShapeInfo(const TensorPtr &tensor, TensorShapeInfo &tensor_shape_info) {
  Expr axis_size;
  GE_ASSERT_TRUE(tensor->repeat.size() == tensor->stride.size());
  size_t vectorized_size = tensor->repeat.size();
  for (size_t i = 0UL; i < vectorized_size; ++i) {
    tensor_shape_info.dims.emplace_back(tensor->repeat[i]);
  }
  if (tensor_shape_info.dims.empty()) {
    tensor_shape_info.dims.emplace_back(ge::sym::kSymbolOne);
  } else {
    UpdateDim(tensor->stride, tensor_shape_info.dims);
  }
  tensor_shape_info.data_type = tensor->data_type;
  tensor_shape_info.loc = tensor->loc;
  tensor_shape_info.data_type_size = tensor->data_type_size;
  tensor_shape_info.repeats = tensor->repeat;
  tensor_shape_info.strides = tensor->stride;
  tensor_shape_info.input_strides = tensor->input_stride;
  return ge::SUCCESS;
}

ge::Status PipePerfExpr::GetTensorShapes(const NodeInfo &node, std::vector<TensorShapeInfo> &input_dims,
                                     std::vector<TensorShapeInfo> &output_dims) const {
  for (const auto &tensor : node.inputs) {
    TensorShapeInfo tensor_shape_info;
    GE_ASSERT_SUCCESS(GetTensorShapeInfo(tensor, tensor_shape_info),
                       "Get node [%s] in tensor shape[%s] failed.", node.name.c_str(), tensor->name.c_str());
    input_dims.emplace_back(tensor_shape_info);
  }
  for (const auto &tensor : node.outputs) {
    TensorShapeInfo tensor_shape_info;
    GE_ASSERT_SUCCESS(GetTensorShapeInfo(tensor, tensor_shape_info),
                       "Get node [%s] out tensor shape[%s] failed.", node.name.c_str(), tensor->name.c_str());
    output_dims.emplace_back(tensor_shape_info);
  }
  return ge::SUCCESS;
}

ge::Status PipePerfExpr::GetNodePerf(const NodeInfo &node, std::map<PipeType, Expr> &node_perf, std::map<Expr, TenaryOp, ExprCmp> &tenary_ops) {
  const auto &node_type = node.node_type;
  const auto &node_unit = node.node_unit;
  std::vector<TensorShapeInfo> inputs;
  std::vector<TensorShapeInfo> outputs;
  GE_ASSERT_SUCCESS(GetTensorShapes(node, inputs, outputs), "Get tensor shape failed!");
  for (size_t i = 0; i < inputs.size(); i++) {
    GELOGD("node[%s, %s] input[%zu] shape: {%s}", node.name.c_str(), node.node_type.c_str(), i,
           inputs[i].GetDimExpr().c_str());
  }
  for (size_t i = 0; i < outputs.size(); i++) {
    GELOGD("node[%s, %s] output[%zu] shape: {%s}", node.name.c_str(), node.node_type.c_str(), i,
           outputs[i].GetDimExpr().c_str());
  }
  auto perf_func = EvalCosts::Instance().GetFunc(node_type);
  if (perf_func == nullptr) {
    GELOGD("Get node type [%s] perf func failed.", node_type.c_str());
    perf_func = EvalCosts::Instance().GetFunc(node_unit);
  }
  GE_ASSERT_NOTNULL(perf_func, "Get node type [%s] perf func failed, node unit[%s].", node_type.c_str(), node_unit.c_str());
  PerfOutputInfo perf_res;
  if (perf_func(inputs, outputs, node.node_ptr, perf_res) != ge::SUCCESS) {
    node_perf.clear();
  }
  GE_ASSERT_SUCCESS(UpdatePerfRes(node, perf_res, node_perf, tenary_ops));
  return ge::SUCCESS;
}

ge::Status PipePerfExpr::GetNodePerfWithL2(const NodeInfo &node, std::map<PipeType, Expr> &node_perf,
                                       std::map<uint32_t, HardwareDef> &buffer_map, std::map<Expr, TenaryOp, ExprCmp> &tenary_ops) {
  const auto &node_type = node.node_type;
  std::vector<TensorShapeInfo> inputs;
  std::vector<TensorShapeInfo> outputs;
  GE_ASSERT_SUCCESS(GetTensorShapes(node, inputs, outputs), "Get tensor shape failed!");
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
  GE_ASSERT_NOTNULL(perf_func, "Get node type [%s] perf func failed.", node_type.c_str());
  PerfOutputInfo perf_res;
  GE_ASSERT_SUCCESS(perf_func(inputs, outputs, node.node_ptr, perf_res));
  GE_ASSERT_SUCCESS(UpdatePerfRes(node, perf_res, node_perf, tenary_ops));
  return ge::SUCCESS;
}

// 如果node类型是data且输入tensor是gm，此时如果tensor有stride==0情况就认为数据来源是L2, broadcast场景
bool PipePerfExpr::CheckInputL2ApiNodes(const NodeInfo &node, const std::vector<TensorPtr> &l2_inputs,
                                        const std::map<uint32_t, uint32_t> &tensor_ids) const {
  (void)node;
  (void)l2_inputs;
  (void)tensor_ids;
  return false;
}

ge::Status PipePerfExpr::GetNodeExeTime(const NodeInfo &node, const ExeTimePassManager &exe_time_mgr, TenaryOp &cur_exe_time) const {
  Expr exe_time = CreateExpr(1U);
  for (auto &loop_axis : node.loop_axes) {
    exe_time = ge::sym::Mul(exe_time, loop_axis->repeat);
  }
  GE_ASSERT_TRUE(IsValid(exe_time), "Get node exe times expr failed.");
  cur_exe_time = exe_time_mgr.UpdateNodeExeTime(node, exe_time);
  std::string exe_time_name = node.name + "_exe_time";
  cur_exe_time.SetVariable(CreateExpr(exe_time_name.c_str()));
  ArgListManager::GetInstance().SetArgExpr(exe_time_name, cur_exe_time.GetVariable());
  return ge::SUCCESS;
}

void PipePerfExpr::TensorRangePrint(TensorRange &tensor_range, const string &name) const {
  std::stringstream ss;
  ss << name << std::endl;
  for (auto range : tensor_range) {
    ss << "[";
    for (auto dim : range) {
      ss << "[" << dim.lower_bound << ", " << dim.upper_bound << "]" << ",";
    }
    ss << "]";
  }
  GELOGD("%s", ss.str().c_str());
}

ge::Status PipePerfExpr::AddPerf(const Expr &node_exe_times, const std::map<PipeType, Expr> &node_perf, std::map<PipeType, Expr> &pipe_costs) const {
  Expr pipe_cost;
  for (const auto &pair : node_perf) {
    GELOGD("Get perf times [%s] at [%s]", pair.second.Str().get(), PipeType2Str.at(pair.first).c_str());
    pipe_cost = ge::sym::Mul(node_exe_times, pair.second);
    auto iter = pipe_costs.find(pair.first);
    if (iter == pipe_costs.end()) {
      pipe_costs[pair.first] = pipe_cost;
    } else {
      pipe_costs[pair.first] = pipe_cost + pipe_costs[pair.first];
    }
  }
  return ge::SUCCESS;
}

ge::Status PipePerfExpr::GetPerfExpr(std::map<PipeType, Expr> &pipe_costs, std::map<Expr, TenaryOp, ExprCmp> &tenary_ops) {
  std::unordered_set<std::string> skip_node_types = {kNodeData, kNodeWorkspace, kNodeWorkspaceWithInput, kNodeOutput,
                                                     kNodeTbufData, kScalar};
  ExeTimePassManager exe_time_mgr(tuning_space_);
  for (const auto &node : tuning_space_->node_infos) {
    // 跳过不算pipe性能的node
    if (skip_node_types.count(node.node_type) != 0U) {
      continue;
    }
    std::vector<TensorPtr> l2_inputs; // 涉及L2的tensor
    std::map<uint32_t, uint32_t> tensor_ids; // stride==0的index
    bool is_input_from_l2 = CheckInputL2ApiNodes(node, l2_inputs, tensor_ids);
    if (is_input_from_l2) {
      return ge::SUCCESS;
    } else {
      TenaryOp node_exe_times;
      GE_ASSERT_SUCCESS(GetNodeExeTime(node, exe_time_mgr, node_exe_times),
                         "Get node [%s] exec times failed.", node.name.c_str());
      Expr exe_var = node_exe_times.GetVariable();
      tenary_ops[exe_var] = node_exe_times;
      GELOGD("Get node [%s] exe times [%s]", node.name.c_str(), node_exe_times.GetTenaryOpStr().c_str());
      std::map<PipeType, Expr> node_perf;
      GE_ASSERT_SUCCESS(GetNodePerf(node, node_perf, tenary_ops),
                         "Get node [%s] perf failed.", node.name.c_str());
      GE_ASSERT_SUCCESS(AddPerf(exe_var, node_perf, pipe_costs));
    }
  }
  auto iter = pipe_costs.find(PipeType::AIV_MTE2);
  if (iter != pipe_costs.end()) {
    iter->second = ge::sym::Add(iter->second, kMte2PipeHeadcost);
  }
  iter = pipe_costs.find(PipeType::AIV_MTE3);
  if (iter != pipe_costs.end()) {
    iter->second = ge::sym::Add(iter->second, kMte3PipeHeadcost);
  }
  iter = pipe_costs.find(PipeType::AIV_VEC);
  if (iter != pipe_costs.end()) {
    iter->second = ge::sym::Add(iter->second, kVecheadcost);
  }
  return ge::SUCCESS;
}
}  // namespace att
