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

#ifndef EXPR_GEN_PIPE_PERF_EXPR_H_
#define EXPR_GEN_PIPE_PERF_EXPR_H_

#include "base/base_types.h"
#include "parser/tuning_space.h"
#include "set_operation.h"
#include "api_perf_register/ascendc_api_perf.h"

namespace att {
using ParentChildsMap = std::map<const SubAxis *, std::vector<std::set<const SubAxis *>>>;
using OrigAxisTree = std::map<std::vector<SubAxis *>, ParentChildsMap>;
class PipePerfExpr {
public:
  explicit PipePerfExpr(const TuningSpacePtr &tuning_space) : tuning_space_(tuning_space) {}
  ~PipePerfExpr() = default;
  ge::Status GetPerfExpr(std::map<PipeType, Expr> &pipe_costs);

private:
  // 把tensor信息转换为tensor shape
  ge::Status GetTensorShapes(const NodeInfo &node, std::vector<TensorShapeInfo> &input_dims,
                         std::vector<TensorShapeInfo> &output_dims);

  // 获取node 性能计算表达式
  ge::Status GetNodePerf(const NodeInfo &node, std::map<PipeType, Expr> &node_perf);
  
  // 获取node loop times
  ge::Status GetNodeExeTime(const NodeInfo &node, Expr &exe_time) const;

  ge::Status AddPerf(const Expr &node_exe_times, const std::map<PipeType, Expr> &node_perf, std::map<PipeType, Expr> &pipe_costs);

  void GetAxisTrees();
    
  // -------------- 以下为L2的建模，可以拆一个类出去管理------------------
  // 后期L2 node性能表达式
  ge::Status GetNodePerfWithL2(const NodeInfo &node, std::map<PipeType, Expr> &node_perf,
                           std::map<uint32_t, HardwareDef> &buffer_map);

  // 判断node是否涉及L2， broadcast场景
  bool CheckInputL2ApiNodes(const NodeInfo &node, const std::vector<TensorPtr> &l2_inputs,
                            const std::map<uint32_t, uint32_t> &tensor_ids) const;
                            ge::Status GetTensorRange(std::vector<std::unordered_map<uint32_t, TensorRange>> &input_tensor_range,
                        const NodeInfo &node, std::vector<TensorPtr> &l2_inputs);

  ge::Status GetL2PerfExpr(std::map<PipeType, Expr> &pipe_costs, const NodeInfo &node,
                       std::vector<TensorPtr> &l2_inputs, std::map<uint32_t, uint32_t> &tensor_ids);
                                  
  // tensor信息打印
  void TensorRangePrint(TensorRange &tensor_range, const string &name) const;

  TuningSpacePtr tuning_space_;
  OrigAxisTree axis_relations_tree_;
};
std::map<std::vector<SubAxis *>, std::vector<const SubAxis *>> GetAxisGroup(const std::vector<SubAxis *> &axis_list);
void GetContinusAxis(const std::map<SubAxis *, Expr> &axis_stride,
  SubAxis *&innerest_continus_axis,
  SubAxis *&outer_continus_axis);
void ModifyAxisTrees(const TuningSpacePtr &tuning_space,
  std::map<const SubAxis *, std::vector<std::set<const SubAxis *>>> &parent_to_child_groups);
const SubAxis *GetAxisTreeRoot(const ParentChildsMap &parent_childs);
void MergeSubAxis(const SubAxis *root,
  const std::map<const SubAxis *, std::vector<std::set<const SubAxis *>>> &parent_to_childs,
  const std::set<const SubAxis *> &nodes, std::vector<const SubAxis *> &visited_orders);
ge::Status GetTensorShapeInfo(const OrigAxisTree &axis_trees, const std::vector<SubAxis *> &sched_axis,
  const TensorPtr &tensor, TensorShapeInfo &tensor_shape_info);
ge::Status GetCoSubAxis(const std::vector<const SubAxis *> &sched_axis, const std::vector<const SubAxis *> &tensor_axis,
  std::vector<const SubAxis *> &co_sub_axis);
ge::Status GetCoSubAxis(const OrigAxisTree &axis_trees, const std::vector<SubAxis *> &in_loop_axis,
  const TensorPtr &tensor, std::vector<std::vector<const SubAxis *>> &co_sub_axis_groups);
const SubAxis *FindCoParent(const SubAxis *emit_axis, const std::set<const SubAxis *> &cond_parents);
void GetAxisOrders(const std::vector<std::vector<const SubAxis *>> &valid_axis,
  const TensorPtr &tensor, std::vector<std::vector<const SubAxis *>> &axis_orders);
std::map<std::vector<SubAxis *>, std::vector<const SubAxis *>> MergeTensorSubAxis(const OrigAxisTree &axis_trees,
  const TensorPtr &tensor);
} // namespace att

#endif // EXPR_GEN_PIPE_PERF_EXPR_H_