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
#include "exe_time_pass.h"
#include "api_perf_register/ascendc_api_perf.h"

namespace att {
using ParentChildsMap = std::map<const SubAxis *, std::vector<std::set<const SubAxis *>>>;
using OrigAxisTree = std::map<std::vector<SubAxis *>, ParentChildsMap>;
class PipePerfExpr {
public:
  explicit PipePerfExpr(const TuningSpacePtr &tuning_space) : tuning_space_(tuning_space) {}
  ~PipePerfExpr() = default;
  ge::Status GetPerfExpr(std::map<PipeType, Expr> &pipe_costs, std::map<Expr, TenaryOp, ExprCmp> &tenary_ops);

private:
  // 把tensor信息转换为tensor shape
  ge::Status GetTensorShapes(const NodeInfo &node, std::vector<TensorShapeInfo> &input_dims,
                         std::vector<TensorShapeInfo> &output_dims) const;

  // 获取node 性能计算表达式
  ge::Status GetNodePerf(const NodeInfo &node, std::map<PipeType, Expr> &node_perf, std::map<Expr, TenaryOp, ExprCmp> &tenary_ops);
  
  // 获取node loop times
  ge::Status GetNodeExeTime(const NodeInfo &node, const ExeTimePassManager &exe_time_mgr, TenaryOp &cur_exe_time) const;

  ge::Status AddPerf(const Expr &node_exe_times, const std::map<PipeType, Expr> &node_perf, std::map<PipeType, Expr> &pipe_costs) const;
  
  // -------------- 以下为L2的建模，可以拆一个类出去管理------------------
  // 后期L2 node性能表达式
  ge::Status GetNodePerfWithL2(const NodeInfo &node, std::map<PipeType, Expr> &node_perf,
                           std::map<uint32_t, HardwareDef> &buffer_map, std::map<Expr, TenaryOp, ExprCmp> &tenary_ops);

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
};
ge::Status GetTensorShapeInfo(const TensorPtr &tensor, TensorShapeInfo &tensor_shape_info);
} // namespace att

#endif // EXPR_GEN_PIPE_PERF_EXPR_H_