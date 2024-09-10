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

#include "tiling_data_manager.h"
#include <regex>
#include "gen_model_info/expr_gen/arg_list_manager.h"

namespace att {
namespace {
constexpr int32_t kNotAlignedSize = 1;  // if align is 1, do not need align
constexpr char kLoopNumSuffix[] = "_loop_num";
constexpr char kTailSizeSuffix[] = "_tail_size";
// (kTilingDataPrefix + tiling_data + kTilingDataSuffix) equal to tiling_data in real code.
// for example, tail_size in real code is tiling_data.get_tail_size()
constexpr char kTilingDataPrefix[] = "tiling_data.get_";
constexpr char kTilingDataSuffix[] = "()";
constexpr char kGetSizeSuffix[] = "_align_size";
constexpr char kBlockDim[] = "block_dim";
const std::unordered_map<TilingDataType, std::string> kAxisTilingDataTypeToAnnotation = {
    {TilingDataType::AXIS_ALIGNED_SIZE,
     "// 参数：{轴}_aligned_size\n"
     "// 含义：本轴对其后的大小\n"
     "// 约束：仅Ascend IR表达了对齐时，才会生成该参数\n"
     "// 计算公式：{轴}_aligned_size = ({轴}_size - 1) * ALIGN_SIZE / ALIGN_SIZE + ALIGN_SIZE"},
    {TilingDataType::AXIS_TAIL_SIZE,
     "// 参数：{轴}_tail_size\n"
     "// 含义：本轴的最后一次循环，需要循环多少次最内轴元素\n"
     "// 约束：仅切分后的内轴会生成该参数(所以最外轴不会生成tail_size)\n"
     "// 计算公式：{轴}_tail_size = ({轴的父轴}_size % {轴}_size) == 0 ? {轴}_size : ({轴的父轴}_size % {轴}_size)"},
    {TilingDataType::AXIS_LOOP_NUM,
     "// 参数：{轴}_loop_num\n"
     "// 含义：本轴的父轴需要循环多少次本轴\n"
     "// 约束：仅切分后的内轴会生成该参数(所以最外轴不会生成loop_num)\n"
     "// 计算公式：{轴}_loop_num = Ceil({轴的父轴}_size % {轴}_size)\n"
     "//                        = (({轴的父轴}_size + {轴}_size) - 1) / {轴}_size"},
    {TilingDataType::SPLIT_OUTER_AXIS_TAIL_TAIL_SIZE,
     "// 参数：{轴的父轴}_tail_{切分类型}_{轴}_tail_size\n"
     "// 含义：本轴的父轴是按照{切分类型}切分后的尾块，父轴的尾块需要循环多少次最内轴元素\n"
     "// 约束：1.仅父轴按照{切分类型}切分时生成该参数；\n"
     "//      2.当前仅支持父轴对Block切分的场景(比如先切Block，后切Tile);\n"
     "// 计算公式：{轴的父轴}_tail_{切分类型}_{轴}_tail_size = ({轴的父轴}_tail_size % {轴}_size) == 0 ? {轴}_size : "
     "//         ({轴的父轴}_tail_size % {轴}_size)"},
    {TilingDataType::SPLIT_OUTER_AXIS_TAIL_LOOP_NUM,
     "// 参数：{轴的父轴}_tail_{切分类型}_{轴}_loop_num\n"
     "// 含义：本轴的父轴是按照{切分类型}切分后的尾块，父轴的尾块需要循环多少次本轴\n"
     "// 约束：1.仅父轴按照{切分类型}切分时生成该参数；\n"
     "//       2.当前仅支持父轴对Block切分的场景(比如先切Block，后切Tile);\n"
     "// 计算公式：{轴的父轴}_tail_{切分类型}_{轴}_loop_num = Ceil({轴的父轴}_tail_size / {轴}_size)\n"
     "//                                                  = (({轴的父轴}_tail_size + {轴}_size) - 1) / {轴}_size"},
    {TilingDataType::SPLIT_OUTER_AXIS_TAIL_LOOP_NUM,
     "// 参数：{轴的父轴}_tail_{切分类型}_{轴}_loop_num\n"
     "// 含义：本轴的父轴是按照{切分类型}切分后的尾块，父轴的尾块需要循环多少次本轴\n"
     "// 约束：1.仅父轴按照{切分类型}切分时生成该参数；\n"
     "//      2.当前仅支持父轴对Block切分的场景(比如先切Block，后切Tile);\n"
     "// 计算公式：{轴的父轴}_tail_{切分类型}_{轴}_loop_num = Ceil({轴的父轴}_tail_size / {轴}_size)\n"
     "//                                               = (({轴的父轴}_tail_size + {轴}_size) - 1) / {轴}_size"},
    {TilingDataType::USED_BLOCK_DIM,
     "// 参数：block_dim\n"
     "// 含义：实际使用的aiv core核数\n"
     "// 约束：所有场景均会生成该参数\n"
     "// 计算公式：block_dim = 所有按照Block切分轴的loop_num的乘积（若未对Block切分，则为1）"}};

bool IsVariable(const std::string &var_or_expr) {
  // 检查匹配是否为变量，即它不是数字且不是函数的一部分
  if (std::all_of(var_or_expr.begin(), var_or_expr.end(), ::isdigit)) {
    return false;  // 是数字则返回false
  }
  // if match is expr, such as (B * N), return false
  std::regex pattern("^[a-zA-Z0-9_]+$");
  return std::regex_match(var_or_expr, pattern);
}

inline std::string GetTilingDataVar(const std::string &var_or_expr) {
  if (IsVariable(var_or_expr)) {
    return kTilingDataPrefix + var_or_expr + kTilingDataSuffix;
  }
  return var_or_expr;
}

std::string StrCalcTail(const std::string &a, const std::string &b) {
  std::stringstream tail_calc_expr;
  tail_calc_expr << "(" << GetTilingDataVar(a) << " % " << GetTilingDataVar(b) << ") == 0 ? " << GetTilingDataVar(b)
                 << " : (" << GetTilingDataVar(a) << " % " << GetTilingDataVar(b) << ")";
  return tail_calc_expr.str();
}

std::string StrCeilDiv(const std::string &a, const std::string &b) {
  // ((a + b) - 1) / b
  std::stringstream ceil_div_expr;
  const auto &tiling_data_b = GetTilingDataVar(b);
  ceil_div_expr << "((" << GetTilingDataVar(a) << " + " << tiling_data_b << ")"
                << " - 1) / " << tiling_data_b;
  return ceil_div_expr.str();
}

std::string StrAlign(const std::string &var, const std::string &align) {
  // (var - 1) * align / align + align
  std::stringstream aligned_expr;
  aligned_expr << "(" << GetTilingDataVar(var) << " - 1) * " << align << " / " << align << " + " << align;
  return aligned_expr.str();
}

Status GetParentAxesTilingDataSize(const SubAxisPtr &axis, std::string &result) {
  std::unordered_set<std::string> parent_contain_vars;
  const auto parent_size = axis->parent_size;
  ATT_CHECK_NOTNULL(parent_size, "Axis[%s] parent size is null", axis->name.c_str());
  for (const auto &primary_arg : parent_size->GetPrimaryArgs()) {
    ATT_CHECK_NOTNULL(primary_arg, "Axis[%s] parent primary_arg is null", axis->name.c_str());
    if (primary_arg->GetExprType() == ExprType::EXPR_VARIABLE) {
      parent_contain_vars.insert(primary_arg->Str());
    }
  }
  // \w 匹配字母、数字及下划线，+ 表示一个或多个
  // 正则表达式用于匹配由字母、数字、下划线组成的变量名
  std::regex var_regex(R"(\b[\w]+\b)");
  std::smatch matches;
  const auto &expression = parent_size->Str();
  std::string::const_iterator search_start(expression.cbegin());
  while (std::regex_search(search_start, expression.cend(), matches, var_regex)) {
    if (!parent_contain_vars.insert(matches[0]).second) {
      result += matches.prefix().str();
      result += kTilingDataPrefix + matches[0].str() + kTilingDataSuffix;
    } else {
      parent_contain_vars.erase(matches[0]);
      result += matches[0].str();
    }
    search_start = matches.suffix().first;  // 更新搜索起始位置
  }
  result += std::string(search_start, expression.cend());  // 添加剩余的字符串
  return SUCCESS;
}

std::string EnsurePrecedence(const std::string &expr) {
  return "(" + expr + ")";
}

std::string GetAxisAlignedSizeName(const std::string &axis_name) {
  constexpr char kAlignedSizeSuffix[] = "_aligned_size";
  return axis_name + std::string(kAlignedSizeSuffix);
}

std::string GetAxisLoopNumName(const std::string &axis_name) {
  return axis_name + std::string(kLoopNumSuffix);
}

std::string GetAxisTailSizeName(const std::string &axis_name) {
  return axis_name + std::string(kTailSizeSuffix);
}

// 轴对应的{外轴}Tail{切分类型}{轴}
std::string GetSplitTailPrefix(const std::string &from_axis_name, const std::string &axis_name) {
  std::string tail_prefix(from_axis_name);
  tail_prefix.append("_tail");
  // TODO need to add var to SubAxis inorder to check if first determine loop_num which result in these tail args
  tail_prefix.append("_block_");
  tail_prefix.append(axis_name);
  return tail_prefix;
}

bool IsAxis1DependAxis2(const SubAxisPtr &axis1, const SubAxisPtr &axis2) {
  std::unordered_set<SubAxisPtr> visited;
  for (const auto &parent_axis : axis1->parent_axis) {
    if (parent_axis->name == axis2->name) {
      return true;
    }
    if (IsAxis1DependAxis2(parent_axis, axis2)) {
      return true;
    }
  }
  return false;
}
}  // namespace

Status AxesTilingDataGen::AddAxesAlignedSize(const std::vector<SubAxisPtr> &sub_axes) {
  for (const auto &sub_axis : sub_axes) {
    // note: all axis aligned is set by user, get_{axis} must be valid
    if (sub_axis->align > kNotAlignedSize) {
      auto axis_size_name = sub_axis->name;
      // axes_aligned_size = (axes_size - 1) / ALIGN_SIZE * ALIGN_SIZE + ALIGN_SIZE
      if (sub_axis->axis_type != AxisPosition::ORIGIN) {
        axis_size_name.append(kGetSizeSuffix);
      }
      const auto align_expr = StrAlign(axis_size_name, std::to_string(sub_axis->align));
      ATT_CHK_STATUS_RET(SetAxisArgExpr(axis_size_name, {TilingDataType::AXIS_ALIGNED_SIZE,
                                                         GetAxisAlignedSizeName(sub_axis->name), align_expr}),
                         "Set aligned size of axis[%s] failed.", sub_axis->name.c_str());
    }
  }
  return SUCCESS;
}

Status AxesTilingDataGen::AddAxesTailSizeAndLoopNum(const std::vector<SubAxisPtr> &sub_axes) {
  // axis_name->axis_base_size
  std::map<std::string, uint32_t> axes_names_to_base_sizes;
  for (const auto &sub_axis : sub_axes) {
    // Only split can make tail size and loop num, INNER axis size provide split base size
    if (sub_axis->axis_type != AxisPosition::INNER) {
      continue;
    }
    // 轴对应的BaseSize
    const auto axis_base_size = ArgListManager::GetInstance().GetArgExpr(sub_axis->name);
    ATT_CHECK_NOTNULL(axis_base_size, "Get axis[%s] base size failed.", sub_axis->name.c_str());
    // 轴的TailSize = 父轴的BaseSize % 轴的BaseSize
    std::string parent_base_size;
    ATT_CHK_STATUS_RET(GetParentAxesTilingDataSize(sub_axis, parent_base_size));
    const auto axis_tail_size = StrCalcTail(parent_base_size, axis_base_size->Str());
    ATT_CHK_STATUS_RET(SetAxisArgExpr(sub_axis->name, {TilingDataType::AXIS_TAIL_SIZE,
                                                       GetAxisTailSizeName(sub_axis->name), axis_tail_size}),
                       "Set axis[%s] tail size failed", sub_axis->name.c_str());
    // 轴的LoopNum = Ceil(父轴的BaseSize / 轴的BaseSize) = (父轴的BaseSize + 轴的BaseSize - 1) / 轴的BaseSize
    const auto axis_loop_num = StrCeilDiv(parent_base_size, axis_base_size->Str());
    ATT_CHK_STATUS_RET(SetAxisArgExpr(sub_axis->name, {TilingDataType::AXIS_LOOP_NUM,
                                                       GetAxisLoopNumName(sub_axis->name), axis_loop_num}),
                       "Set axis[%s] loop num failed", sub_axis->name.c_str());
    ATTLOGD("Add axis[%s] args: tail_size[%s], loop_num[%s], parent_base_size[%s], axis_base_size[%s]",
            sub_axis->name.c_str(), axis_tail_size.c_str(), axis_loop_num.c_str(), parent_base_size.c_str(),
            axis_base_size->Str().c_str());
  }
  return SUCCESS;
}

Status AxesTilingDataGen::AddSplitOuterAxisTailArgs(const std::vector<SubAxisPtr> &sub_axes) {
  for (const auto &sub_axis : sub_axes) {
    if (sub_axis->axis_type != AxisPosition::INNER) {
      continue;
    }
    // INNER axis should only has one parent axis
    if (sub_axis->parent_axis.size() != 1UL) {
      ATTLOGE(FAILED, "INNER axis[%s] parent axis size[%zu] is invalid, which should be 1", sub_axis->name.c_str(),
              sub_axis->parent_axis.size());
      return FAILED;
    }
    const auto parent_axis = sub_axis->parent_axis[0];
    ATTLOGD("INNER axis[%s] parent axis size[%zu] parent_axis->is_bind_multi_core[%d] parent_axis->axis_type[%d]",
            sub_axis->name.c_str(), sub_axis->parent_axis.size(), parent_axis->is_bind_multi_core,
            int(parent_axis->axis_type));
    //  s1
    //   |
    //  /  \
    // s1B s1b(INNER)
    //      |
    //     /  \
    //   s1bT s1bt(INNER, match)
    // 过滤条件：1.仅该轴的父轴为Block切分(后续改进成按照是否先根据LoopNum判断) 2.由于内轴和外轴都会标记，这里仅对内轴处理
    if ((!parent_axis->is_bind_multi_core) || (parent_axis->axis_type != AxisPosition::INNER)) {
      continue;
    }
    const auto parent_axis_tail_size = GetAxisTilingData(parent_axis->name, TilingDataType::AXIS_TAIL_SIZE);
    if (parent_axis_tail_size.second.empty()) {
      ATTLOGE(FAILED, "Get parent axis[%s] tail size failed, axis name[%s]", parent_axis->name.c_str(),
              sub_axis->name.c_str());
      return FAILED;
    }
    // 轴对应的{外轴}Tail{切分类型}{轴}TailSize = {外轴}TailSize % {轴}BaseSize
    const auto axis_base_size = ArgListManager::GetInstance().GetArgExpr(sub_axis->name);
    ATT_CHECK_NOTNULL(axis_base_size, "Get axis[%s] size failed.", sub_axis->name.c_str());
    const auto &axis_base_size_str = axis_base_size->Str();
    const auto tail_part_tail_size = StrCalcTail(parent_axis_tail_size.first, axis_base_size_str);
    ATT_CHK_STATUS_RET(
        SetAxisArgExpr(sub_axis->name, {TilingDataType::SPLIT_OUTER_AXIS_TAIL_TAIL_SIZE,
                                        GetSplitTailPrefix(parent_axis->name, sub_axis->name).append(kTailSizeSuffix),
                                        tail_part_tail_size}),
        "Set split outer axis tail tail size failed, axis[%s]", sub_axis->name.c_str());
    // 轴对应的{外轴}Tail{切分类型}{轴}LoopNum = StrCeilDiv({外轴}TailSize / {轴}BaseSize)
    const auto tail_part_loop_num = StrCeilDiv(parent_axis_tail_size.first, axis_base_size_str);
    ATT_CHK_STATUS_RET(
        SetAxisArgExpr(sub_axis->name, {TilingDataType::SPLIT_OUTER_AXIS_TAIL_LOOP_NUM,
                                        GetSplitTailPrefix(parent_axis->name, sub_axis->name).append(kLoopNumSuffix),
                                        tail_part_loop_num}),
        "Set split outer axis tail loop num failed, axis[%s]", sub_axis->name.c_str());
    ATTLOGD("Add parent axis[%s] tail block axis[%s] args: loop_num[%s], tail_size[%s]", parent_axis->name.c_str(),
            sub_axis->name.c_str(), tail_part_loop_num.c_str(), tail_part_tail_size.c_str());
  }
  return SUCCESS;
}

std::vector<AxisTilingData> AxesTilingDataGen::GetAxisTilingData(const string &axis_name) const {
  std::vector<AxisTilingData> axis_tiling_data_res;
  const auto &axes_tiling_data_iter = axes_tiling_data_map_.find(axis_name);
  const bool found = (axes_tiling_data_iter != axes_tiling_data_map_.cend());
  ATTLOGD("Get axis[%s] tiling data size[%zu]", axis_name.c_str(), found ? axes_tiling_data_iter->second.size() : 0U);
  if (found) {
    return axes_tiling_data_iter->second;
  }
  // can not find tiling of axis
  return axis_tiling_data_res;
}

Status AxesTilingDataGen::SetAxisArgExpr(const std::string &axis_name, const AxisTilingData &axis_tiling_data) {
  axes_tiling_data_map_[axis_name].emplace_back(axis_tiling_data);
  ATTLOGD("Add axis[%s] tiling data:(type:%d, name:%s, expr:%s)", axis_name.c_str(),
          static_cast<int32_t>(axis_tiling_data.arg_type), axis_tiling_data.arg_name.c_str(),
          axis_tiling_data.arg_expr.c_str());
  return SUCCESS;
}

std::pair<std::string, std::string> AxesTilingDataGen::GetAxisTilingData(const std::string &axis_name,
                                                                         const TilingDataType arg_type) const {
  const auto axis_all_tiling_data = GetAxisTilingData(axis_name);
  for (const auto &axis_tiling_data : axis_all_tiling_data) {
    if (arg_type == axis_tiling_data.arg_type) {
      return std::make_pair(axis_tiling_data.arg_name, axis_tiling_data.arg_expr);
    }
  }
  // can not found
  ATTLOGD("Can not find axis tiling data by axis_name[%s], arg_type[%d]", axis_name.c_str(),
          static_cast<int32_t>(arg_type));
  return std::pair<std::string, std::string>();
}

std::vector<std::pair<std::string, std::string>> AxesTilingDataGen::GetTilingDataWithAnnotation() const {
  std::vector<std::pair<std::string, std::string>> tiling_data_names;
  for (const auto &axis_name : ordered_axes_names_) {
    const auto axis_tiling_datas = GetAxisTilingData(axis_name);
    for (const auto &axis_tiling_data : axis_tiling_datas) {
      std::string arg_annotation;
      const auto &annotation_iter = kAxisTilingDataTypeToAnnotation.find(axis_tiling_data.arg_type);
      if (annotation_iter != kAxisTilingDataTypeToAnnotation.cend()) {
        arg_annotation = annotation_iter->second;
      }
      tiling_data_names.emplace_back(axis_tiling_data.arg_name, arg_annotation);
    }
  }
  return tiling_data_names;
}

std::vector<std::pair<std::string, std::string>> AxesTilingDataGen::GetAxesTilingDataWithExpr() const {
  std::vector<std::pair<std::string, std::string>> tiling_datas_exprs;
  std::set<TilingDataType> ordered_type_data_types{};
  std::vector<AxisTilingData> all_axis_tiling_datas;
  for (const auto &ordered_axes_name : ordered_axes_names_) {
    const auto axis_tiling_datas = GetAxisTilingData(ordered_axes_name);
    all_axis_tiling_datas.insert(all_axis_tiling_datas.cend(), axis_tiling_datas.begin(), axis_tiling_datas.end());
  }
  // make sure loop_num/tail_size is before tail_block args
  std::sort(all_axis_tiling_datas.begin(), all_axis_tiling_datas.end(),
            [](const AxisTilingData &a, const AxisTilingData &b) -> bool {
              return static_cast<int32_t>(a.arg_type) < static_cast<int32_t>(b.arg_type);
            });
  tiling_datas_exprs.reserve(all_axis_tiling_datas.size());
  for (const auto &axis_tiling_data : all_axis_tiling_datas) {
    tiling_datas_exprs.emplace_back(std::make_pair(axis_tiling_data.arg_name, axis_tiling_data.arg_expr));
    ATTLOGD("Get axes tiling data(arg_name[%s], arg_expr[%s])", axis_tiling_data.arg_name.c_str(),
            axis_tiling_data.arg_expr.c_str());
  }
  return tiling_datas_exprs;
}

std::vector<std::string> AxesTilingDataGen::GetTilingFuncImpl(const uint32_t tiling_key,
                                                              const std::string &tiling_type) const {
  // gen axes tiling func impl
  std::vector<std::string> impl_codes;
  impl_codes.emplace_back(("void Gencase") +
      (std::to_string(tiling_key)).append("AxesTilingData(" + tiling_type + "& tiling_data) {"));
  // example: tiling_data.set_{{tiling_data_name}}(tiling_data_expr)
  for (const auto &tiling_code : GetAxesTilingDataWithExpr()) {
    impl_codes.emplace_back(("\ttiling_data.set_") + (tiling_code.first) + ("(") + (tiling_code.second) + (");"));
  }
  impl_codes.emplace_back("}\n");
  return impl_codes;
}

void AxesTilingDataGen::MakeSureParentAxesFirst(const TuningSpacePtr &tuning_space) {
  std::vector<SubAxisPtr> ordered_axes;
  for (const auto &axis : tuning_space->sub_axes) {
    ordered_axes.emplace_back(axis);
  }
  std::sort(ordered_axes.begin(), ordered_axes.end(),
            [](const SubAxisPtr &axis1, const SubAxisPtr &axis2) -> bool { return IsAxis1DependAxis2(axis1, axis2); });
  std::stringstream ss;
  for (const auto &ordered_axis : ordered_axes) {
    ordered_axes_names_.emplace_back(ordered_axis->name);
    ss << ordered_axis->name << " ";
  }
  ATTLOGD("Gen ordered(parent first order) axes[%s]", ss.str().c_str());
}

Status AxesTilingDataGen::Init(const TuningSpacePtr &tuning_space) {
  // 添加轴size对齐表达式
  ATT_CHK_STATUS_RET(AddAxesAlignedSize(tuning_space->sub_axes), "Add aligned sizes expr failed.");
  // 添加轴的tail_size和loop_num表达式
  ATT_CHK_STATUS_RET(AddAxesTailSizeAndLoopNum(tuning_space->sub_axes),
                     "Add axis tail sizes and loop num expr failed.");
  // 添加尾块的tail_size和尾块的loop_num表达式
  ATT_CHK_STATUS_RET(AddSplitOuterAxisTailArgs(tuning_space->sub_axes),
                     "Add axis split tail part tail size and loop num expr failed.");
  // make sure parent axes code is before child axes
  MakeSureParentAxesFirst(tuning_space);
  is_initialized_ = true;
  return SUCCESS;
}

std::string AxesTilingDataGen::GetTilingFuncInvoke(const uint32_t tiling_key) const {
  return "\t\tGencase" + std::to_string(tiling_key) + "AxesTilingData(tiling_data);\n";
}

Status GeneralTilingDataGen::Init(const TuningSpacePtr &tuning_space) {
  ATT_CHK_STATUS_RET(AddUsedCoreNum(tuning_space->sub_axes));
  return SUCCESS;
}

Status GeneralTilingDataGen::AddUsedCoreNum(const std::vector<SubAxisPtr> &sub_axes) {
  std::string used_core_num_str;
  constexpr char kNonBlockSplitCoreNum[] = "1";
  for (const auto &sub_axe : sub_axes) {
    if (sub_axe->is_bind_multi_core && (sub_axe->axis_type == AxisPosition::INNER)) {
      if ((axes_tiling_data_gen_ == nullptr) || !axes_tiling_data_gen_->IsInitialized()) {
        ATTLOGE(FAILED, "Axes tiling data gen has not been init.");
        return FAILED;
      }
      const auto axis_loop_num = axes_tiling_data_gen_->GetAxisTilingData(sub_axe->name,
                                                                          TilingDataType::AXIS_LOOP_NUM);
      if (!used_core_num_str.empty()) {
        used_core_num_str.append(" * ");
      }
      used_core_num_str.append(axis_loop_num.second.empty() ? kNonBlockSplitCoreNum
                                                            : EnsurePrecedence(axis_loop_num.second));
    }
  }
  if (used_core_num_str.empty()) {
    used_core_num_str = kNonBlockSplitCoreNum;
  }
  SetGeneralTilingData(TilingDataType::USED_BLOCK_DIM, kBlockDim, used_core_num_str);
  return SUCCESS;
}

void GeneralTilingDataGen::SetGeneralTilingData(const TilingDataType tiling_data_type, const string &tiling_data_name,
                                                const string &tiling_data_expr)  {
  tiling_data_map_[tiling_data_type] = std::make_pair(tiling_data_name, tiling_data_expr);
  ATTLOGD("Add general tiling data:(type:%d, name:%s, expr:%s)", static_cast<int32_t>(tiling_data_type),
          tiling_data_name.c_str(), tiling_data_expr.c_str());
}

std::vector<std::string> GeneralTilingDataGen::GetTilingFuncImpl(const uint32_t tiling_key,
                                                                 const std::string &tiling_type) const {
  std::vector<std::string> impl_codes;
  impl_codes.emplace_back(("void Gencase") +
      (std::to_string(tiling_key)).append("GeneralTilingData(" + tiling_type + "& tiling_data) {"));
  // example: tiling_data.set_{{tiling_data_name}}(tiling_data_expr)
  for (const auto &tiling_code : tiling_data_map_) {
    impl_codes.emplace_back(("\ttiling_data.set_") + (tiling_code.second.first) + ("(") + (tiling_code.second.second) +
        (");"));
  }
  impl_codes.emplace_back("}\n");
  return impl_codes;
}

std::string GeneralTilingDataGen::GetTilingFuncInvoke(const uint32_t tiling_key) const {
  return "\t\tGencase" + std::to_string(tiling_key) + "GeneralTilingData(tiling_data);\n";
}

std::vector<std::pair<std::string, std::string>> GeneralTilingDataGen::GetTilingDataWithAnnotation() const {
  std::vector<std::pair<std::string, std::string>> tiling_data_names;
  for (const auto &general_tiling_data : tiling_data_map_) {
    std::string arg_annotation;
    const auto &annotation_iter = kAxisTilingDataTypeToAnnotation.find(general_tiling_data.first);
    if (annotation_iter != kAxisTilingDataTypeToAnnotation.cend()) {
      arg_annotation = annotation_iter->second;
    }
    tiling_data_names.emplace_back(general_tiling_data.second.first, arg_annotation);
  }
  return tiling_data_names;
}

std::vector<std::string> TilingDataManager::GetTilingFuncImpl(const uint32_t tiling_key,
                                                              const std::string &tiling_type) const {
  // gen axes tiling func impl
  std::vector<std::string> impl_codes;
  for (const auto &tiling_data_gen : GetTilingDataGens(tiling_key)) {
    const auto &impl_code = tiling_data_gen->GetTilingFuncImpl(tiling_key, tiling_type);
    impl_codes.insert(impl_codes.end(), impl_code.cbegin(), impl_code.cend());
  }
  return impl_codes;
}

std::string TilingDataManager::GetTilingFuncInvoke(const uint32_t tiling_key) const {
  std::string invoke_code;
  for (const auto &tiling_data_gen : GetTilingDataGens(tiling_key)) {
    invoke_code.append(tiling_data_gen->GetTilingFuncInvoke(tiling_key));
  }
  return invoke_code;
}

Status TilingDataManager::GenTilingData(const TuningSpacePtr &tuning_space, const uint32_t tiling_key,
                                        bool block_dim_only) {
  graphs_tiling_data_gens_[tiling_key] = {};
  // Init tiling data gen
  auto axes_tiling_data_gen = MakeShared<AxesTilingDataGen>();
  if (axes_tiling_data_gen == nullptr) {
    ATTLOGE(FAILED, "Init AxesTilingDataGen failed, tiling_key[%u].", tiling_key);
    return FAILED;
  }
  ATT_CHK_STATUS_RET(axes_tiling_data_gen->Init(tuning_space));
  if (!block_dim_only) {
    graphs_tiling_data_gens_[tiling_key].emplace_back(axes_tiling_data_gen);
  }
  auto general_tiling_data_gen = MakeShared<GeneralTilingDataGen>(axes_tiling_data_gen);
  if (general_tiling_data_gen == nullptr) {
    ATTLOGE(FAILED, "Init GeneralTilingDataGen failed, tiling_key[%u].", tiling_key);
    return FAILED;
  }
  ATT_CHK_STATUS_RET(general_tiling_data_gen->Init(tuning_space));
  block_dim_data_gens_[tiling_key] = general_tiling_data_gen;
  return SUCCESS;
}

std::vector<std::pair<std::string, std::string>> TilingDataManager::GetTilingDataWithAnnotation(
    const uint32_t tiling_key) const {
  std::vector<std::pair<std::string, std::string>> res;
  const auto &iter = graphs_tiling_data_gens_.find(tiling_key);
  if (iter == graphs_tiling_data_gens_.cend()) {
    return res;
  }
  for (const auto &tiling_data_gen : iter->second) {
    auto data_with_annotation = tiling_data_gen->GetTilingDataWithAnnotation();
    res.insert(res.end(), data_with_annotation.cbegin(), data_with_annotation.cend());
  }
  return res;
}

std::vector<TilingDataGenPtr> TilingDataManager::GetTilingDataGens(const uint32_t tiling_key) const {
  const auto &iter = graphs_tiling_data_gens_.find(tiling_key);
  if (iter != graphs_tiling_data_gens_.cend()) {
    return iter->second;
  }
  return std::vector<TilingDataGenPtr>{};
}

std::vector<std::pair<std::string, std::string>> TilingDataManager::GetGeneralPostAnnotation(
    const uint32_t tiling_key) const {
  std::vector<std::pair<std::string, std::string>> res;
  const auto &iter = block_dim_data_gens_.find(tiling_key);
  if (iter == block_dim_data_gens_.cend()) {
    return res;
  }
  auto data_with_annotation = iter->second->GetTilingDataWithAnnotation();
  res.insert(res.end(), data_with_annotation.cbegin(), data_with_annotation.cend());
  return res;
}

std::vector<std::string> TilingDataManager::GetGeneralPostTilingFuncImpl(const uint32_t tiling_key,
    const std::string &tiling_type) const {
  // gen axes tiling func impl
  std::vector<std::string> impl_codes;
  if (block_dim_data_gens_.find(tiling_key) != block_dim_data_gens_.end()) {
    const auto &impl_code = block_dim_data_gens_.at(tiling_key)->GetTilingFuncImpl(tiling_key, tiling_type);
    impl_codes.insert(impl_codes.end(), impl_code.cbegin(), impl_code.cend());
  }
  return impl_codes;
}

std::string TilingDataManager::GetGeneralPostTilingFuncInvoke(const uint32_t tiling_key) const {
  std::string invoke_code;
  if (block_dim_data_gens_.find(tiling_key) != block_dim_data_gens_.end()) {
    invoke_code.append(block_dim_data_gens_.at(tiling_key)->GetTilingFuncInvoke(tiling_key));
  }
  return invoke_code;
}
}  // namespace att