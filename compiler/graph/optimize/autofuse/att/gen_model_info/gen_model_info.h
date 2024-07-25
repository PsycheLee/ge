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

#ifndef GEN_MODEL_INFO_H_
#define GEN_MODEL_INFO_H_

#include <string>
#include <vector>
#include <map>
#include "log.h"
#include "ascir.h"
#include "expr.h"
#include "base_types.h"

namespace att {
// NO_TAIL用于modelifno等式约束表达父轴大小要整除子轴，no_tail对应的表达式应为div
const std::string g_father_to_child_no_tail = "NO_TAIL";
// NORMAL 用于modelinfo不等式约束中表达父轴大于子轴， normal对应的表达式应为sub
const std::string g_father_to_child_larger = "NORMAL";

struct SymInfo {
  SymInfo() = default;
  explicit SymInfo(const Expr& e) : symbol_expr(e) {}
  virtual ~SymInfo() = default;
  Expr symbol_expr;
};
using SymInfoPtr = std::shared_ptr<SymInfo>;

struct SymVarInfo : public SymInfo {
  explicit SymVarInfo(const Expr& e) : SymInfo(e) {}
  ~SymVarInfo() = default;
  uint32_t align;
  std::vector<HardwareDef> related_scope;
  Expr max_value;
};
using SymVarInfoPtr = std::shared_ptr<SymVarInfo>;

struct SymConstInfo : public SymInfo {
  explicit SymConstInfo(const Expr& e) : SymInfo(e) {}
  ~SymConstInfo() = default;
  uint32_t const_value{0};
};
using SymConstInfoPtr = std::shared_ptr<SymConstInfo>;

struct AttAxis {
  std::string name;  // 轴的名称
  AxisPosition axis_pos;  // 切分轴的位置。origin原始轴，对应求解问题的输入，inner轴，对应待求解变量，outter轴可由origin和inner轴推导
  bool bind_multicore;  // 是否绑多核
  bool is_last;  // 原始轴的最内切分轴，用于设定轴的默认初始值
  bool is_node_innerest_dim;  // 是否是某个node的最内轴，用于决定轴的搜索优先级
  SymInfoPtr size;  // 用于表达轴的size
  std::vector<std::shared_ptr<AttAxis>> orig_axis;  // 原始轴的信息
  std::shared_ptr<AttAxis> parent_axis;  // 父轴的信息
};

using AttAxisPtr = std::shared_ptr<AttAxis>;

struct ATTConfig {
  std::vector<std::string> config_names;
  std::map<std::string, std::string> config_value;
};

struct ModelInfo {
  uint32_t tiling_case_id;
  std::map<HardwareDef, Expr> hardware_cons;  // 用于描述硬件约束
  std::map<std::string, std::vector<Expr>> eq_exprs;  // 用于描述等式约束,切分轴之间的整除约束key值为NO_TAIL
  std::map<std::string, std::vector<Expr>> leq_exprs;  // 用于描述不等式约束
  std::map<PipeType, Expr> objects;  // 用于描述目标表达式
  std::vector<AttAxisPtr> arg_list;  // 用于描述轴以及轴size的信息
};

using TilingModelInfo = std::vector<ModelInfo>;

inline Expr Var(std::string name, bool positive = true, bool isInteger = true) {
  Expr symbol_expr = MakeShared<PolyExpr>();;
  symbol_expr->SetStringValue(name);
  return symbol_expr;
}

Status GeneralModelInfo(const ascir::Graph &graph, ModelInfo &model_info);
Status GeneralModelInfo(std::vector<ascir::Graph> &graph_list, std::vector<ModelInfo> &model_info_list);
Status MakeJson(ModelInfo &model_info, std::string &json_info);
Status MakeJson(std::vector<ModelInfo> &model_info_list, std::string &json_info);
} // namespace att

#endif // GEN_MODEL_INFO_H_
