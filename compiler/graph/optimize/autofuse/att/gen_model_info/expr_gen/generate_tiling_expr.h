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

#ifndef EXPR_GEN_GENERATE_TILING_EXPR_H_
#define EXPR_GEN_GENERATE_TILING_EXPR_H_

#include <vector>
#include <string>
#include <map>
#include "base_types.h"
#include "gen_model_info.h"
#include "error_code.h"
#include "parser/tuning_space.h"

namespace att {
class GenerateTilingExpr {
public:
  explicit GenerateTilingExpr(TuningSpacePtr tuning_space) : tuning_space_(tuning_space) {}
  virtual ~GenerateTilingExpr() = default;

  Status Generate(ModelInfo &model_info);
private:
  // 获取tensor内存占用表达式
  Status GetTensorExpr(std::map<std::string, Expr> &tensor_exprs);

  // 获取workSpace占用信息
  Status GetWorkSpaceSize(Expr &workspace_size, std::map<HardwareDef, Expr> &hardware_cons);

  // 获取内存相关的约束
  Status GetBufConstraint(std::map<HardwareDef, Expr> &hardware_cons,
                          std::map<std::string, Expr> &container_exprs);

  // 获取算子流水约束
  Status GetPipePerformance(std::map<PipeType, Expr> &pipe_perf_object);

  // 获取block dim约束
  Status GetCoreConstraint(std::map<HardwareDef, Expr> &hardware_cons);

  // 创建一个model info的轴
  Status MakeArg(const SubAxis *sub_axis, std::map<const SubAxis *, std::set<HardwareDef>> related_scopes,
                 AttAxisPtr &arg_info) const;

  // 获取所有轴信息
  Status GetSubAxisArgs(std::vector<AttAxisPtr> &arg_lists);

  // 获取轴和父轴约束
  void GetAxisConstraints(std::map<std::string, std::vector<std::pair<Expr, Expr>>> &eq_exprs,
                          std::map<std::string, std::vector<Expr>> &leq_exprs);
  
  // 获取output数量
  void GetOutputSize(uint32_t &output_size);

#ifdef OPEN_SPARSE
  // sparse场景
  void GetSparseArgs(std::vector<SparseArg> &sparse_args,
                     std::vector<std::string> &sparse_args_name);
#endif

  TuningSpacePtr tuning_space_;
};
} // namespace att

#endif // EXPR_GEN_GENERATE_TILING_EXPR_H_