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

#include "tiling_data_generator.h"
#include <regex>
#include <unordered_set>
#include <set>
#include "log.h"

namespace att {
namespace {
constexpr int32_t kNotAlignedSize = 1;  // if align is 1, do not need align
constexpr char kLoopNumSuffix[] = "_loop_num";
constexpr char kTailSizeSuffix[] = "_tail_size";
// (kTilingDataPrefix + tiling_data + kTilingDataSuffix) equal to tiling_data in real code.
// for example, tail_size in real code is tiling_data.get_tail_size()
constexpr char kTilingDataPrefix[] = "tiling_data.get_";
constexpr char kTilingDataSuffix[] = "()";
constexpr char kGetSizeSuffix[] = "_size";
constexpr char kBlockDim[] = "block_dim";
constexpr char kGmSize[] = "gm_size";
const std::unordered_map<TilingDataType, std::string> kTilingDataTypeToAnnotation = {
    {TilingDataType::AXIS_ALIGNED_SIZE,
     "  // 参数：{轴}_aligned_size\n"
     "  // 含义：本轴对其后的大小\n"
     "  // 约束：仅Ascend IR表达了对齐时，才会生成该参数\n"
     "  // 计算公式：{轴}_aligned_size = ({轴}_size - 1) * ALIGN_SIZE / ALIGN_SIZE + ALIGN_SIZE"},
    {TilingDataType::AXIS_TAIL_SIZE,
     "  // 参数：{轴}_tail_size\n"
     "  // 含义：本轴的最后一次循环，需要循环多少次最内轴元素\n"
     "  // 约束：仅切分后的内轴会生成该参数(所以最外轴不会生成tail_size)\n"
     "  // 计算公式：{轴}_tail_size = ({轴的父轴}_size % {轴}_size) == 0 ? {轴}_size : ({轴的父轴}_size % {轴}_size)"},
    {TilingDataType::AXIS_LOOP_NUM,
     "  // 参数：{轴}_loop_num\n"
     "  // 含义：本轴的父轴需要循环多少次本轴\n"
     "  // 约束：仅切分后的内轴会生成该参数(所以最外轴不会生成loop_num)\n"
     "  // 计算公式：{轴}_loop_num = Ceil({轴的父轴}_size % {轴}_size)\n"
     "  //                        = (({轴的父轴}_size + {轴}_size) - 1) / {轴}_size"},
    {TilingDataType::SPLIT_OUTER_AXIS_TAIL_TAIL_SIZE,
     "  // 参数：{轴的父轴}_tail_{切分类型}_{轴}_tail_size\n"
     "  // 含义：本轴的父轴是按照{切分类型}切分后的尾块，父轴的尾块需要循环多少次最内轴元素\n"
     "  // 约束：1.仅父轴按照{切分类型}切分时生成该参数；\n"
     "  //      2.当前仅支持父轴对Block切分的场景(比如先切Block，后切Tile);\n"
     "  // 计算公式：{轴的父轴}_tail_{切分类型}_{轴}_tail_size = ({轴的父轴}_tail_size % {轴}_size) == 0 ? {轴}_size : "
     "  //         ({轴的父轴}_tail_size % {轴}_size)"},
    {TilingDataType::SPLIT_OUTER_AXIS_TAIL_LOOP_NUM,
     "  // 参数：{轴的父轴}_tail_{切分类型}_{轴}_loop_num\n"
     "  // 含义：本轴的父轴是按照{切分类型}切分后的尾块，父轴的尾块需要循环多少次本轴\n"
     "  // 约束：1.仅父轴按照{切分类型}切分时生成该参数；\n"
     "  //       2.当前仅支持父轴对Block切分的场景(比如先切Block，后切Tile);\n"
     "  // 计算公式：{轴的父轴}_tail_{切分类型}_{轴}_loop_num = Ceil({轴的父轴}_tail_size / {轴}_size)\n"
     "  //                                                  = (({轴的父轴}_tail_size + {轴}_size) - 1) / {轴}_size"},
    {TilingDataType::SPLIT_OUTER_AXIS_TAIL_LOOP_NUM,
     "  // 参数：{轴的父轴}_tail_{切分类型}_{轴}_loop_num\n"
     "  // 含义：本轴的父轴是按照{切分类型}切分后的尾块，父轴的尾块需要循环多少次本轴\n"
     "  // 约束：1.仅父轴按照{切分类型}切分时生成该参数；\n"
     "  //      2.当前仅支持父轴对Block切分的场景(比如先切Block，后切Tile);\n"
     "  // 计算公式：{轴的父轴}_tail_{切分类型}_{轴}_loop_num = Ceil({轴的父轴}_tail_size / {轴}_size)\n"
     "  //                                               = (({轴的父轴}_tail_size + {轴}_size) - 1) / {轴}_size"},
    {TilingDataType::USED_BLOCK_DIM,
     "  // 参数：block_dim\n"
     "  // 含义：实际使用的aiv core核数\n"
     "  // 约束：所有场景均会生成该参数\n"
     "  // 计算公式：block_dim = 所有按照Block切分轴的loop_num的乘积（若未对Block切分，则为1）"},
    {TilingDataType::BUFFER_SIZE,
     "  // 含义：Tbuf或者Queue使用的内存大小\n"
     "  // 约束：定义了Tbuf或者Queue则会生成该参数\n"
     "  // 计算公式：若该内存被多个算子使用，不考虑内存复用，则大小为各个算子的总和，考虑内存复用则为峰值时刻内存"},
    {TilingDataType::TENSOR_SIZE, "  // 含义：Tensor所占用内存大小"},
    {TilingDataType::ATTR_PARAMS, "  // 含义:属性参数定义"},
    {TilingDataType::GM_SIZE, "  // 含义：GM的总大小"},
    {TilingDataType::OUTPUT_GM_SIZE, "  // 含义：输出的gm大小"},
    {TilingDataType::OUTPUT_SINGLE_CORE_SIZE, "  // 含义：单核输出的gm大小"}};
using IsGenEnableFunc = std::function<bool(const ExtraInfoConfig &)>;
const std::unordered_map<TilingDataGenType, IsGenEnableFunc> kIsGenEnableFuncMap = {
    {TilingDataGenType::AXES_TILING_DATA_GEN,
     [](const ExtraInfoConfig &config) -> bool { return config.do_axes_calc; }},
    {TilingDataGenType::GENERAL_TILING_DATA_GEN,
     [](const ExtraInfoConfig &config) -> bool {
       (void)config;
       return true;
     }},
    {TilingDataGenType::ALL_TILING_DATA_GEN,
     [](const ExtraInfoConfig &config) -> bool {
       (void)config;
       return true;
     }},
    {TilingDataGenType::MEMORY_TILING_DATA_GEN,
     [](const ExtraInfoConfig &config) -> bool { return config.do_buf_use_calc; }},
    {TilingDataGenType::ATTR_TILING_DATA_GEN,
     [](const ExtraInfoConfig &config) -> bool { return config.with_tiling_ctx; }}};

bool IsGenEnable(const TilingDataGenType tiling_data_gen_type) {
  const auto iter = kIsGenEnableFuncMap.find(tiling_data_gen_type);
  return (iter != kIsGenEnableFuncMap.cend()) && iter->second;
}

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

std::string StrMul(const std::string &a, const std::string &b) {
  // a * b
  return GetTilingDataVar(a) + " * " + GetTilingDataVar(b);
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

Status GetOneParentAxesTilingDataSize(const AttAxisPtr &parent_size, std::string &result) {
  std::unordered_set<std::string> parent_contain_vars;
  ATT_CHECK_NOTNULL(parent_size->size);
  ATT_CHECK_NOTNULL(parent_size->size->symbol_expr);
  for (const auto &primary_arg : parent_size->size->symbol_expr->GetPrimaryArgs()) {
    ATT_CHECK_NOTNULL(primary_arg, "Axis[%s] parent primary_arg is null", parent_size->name.c_str());
    if (primary_arg->GetExprType() == ExprType::EXPR_VARIABLE) {
      parent_contain_vars.insert(primary_arg->Str());
    }
  }
  // \w 匹配字母、数字及下划线，+ 表示一个或多个
  // 正则表达式用于匹配由字母、数字、下划线组成的变量名
  std::regex var_regex(R"(\b[\w]+\b)");
  std::smatch matches;
  const auto &expression = parent_size->size->symbol_expr->Str();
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
std::string GetSplitTailPrefix(const std::string &from_axis_name, const AttAxisPtr &axis) {
  std::string tail_prefix(from_axis_name);
  tail_prefix.append("_tail");
  tail_prefix.append(axis->bind_multicore ? "_block_" : "_tile_");
  tail_prefix.append(axis->name);
  return tail_prefix;
}

bool IsAxis1DependAxis2(const AttAxisPtr &axis1, const AttAxisPtr &axis2) {
  std::unordered_set<AttAxisPtr> visited;
  for (const auto &parent_axis : axis1->from_axis) {
    if (parent_axis->name == axis2->name) {
      return true;
    }
    if (IsAxis1DependAxis2(parent_axis, axis2)) {
      return true;
    }
  }
  return false;
}

void SetTilingData(const TilingDataType tiling_data_type, const std::string &tiling_data_name,
                   const std::string &tiling_data_expr, TilingDataMap &tiling_data_map) {
  tiling_data_map[tiling_data_name] = std::make_pair(tiling_data_type, tiling_data_expr);
  ATTLOGD("Add tiling data:(type:%d, name:%s, expr:%s)", static_cast<int32_t>(tiling_data_type),
          tiling_data_name.c_str(), tiling_data_expr.c_str());
}
}  // namespace

Status AxesTilingDataGen::AddAxesAlignedSize() {
  for (const auto &axis : model_info_.arg_list) {
    // note: all axis aligned is set by user, get_{axis} must be valid
    const auto &axis_size_var = std::dynamic_pointer_cast<SymVarInfo>(axis->size);
    if ((axis->axis_pos == AxisPosition::ORIGIN) && (axis_size_var != nullptr) &&
        (axis_size_var->align > kNotAlignedSize)) {
      std::string axis_size_name;
      // axes_aligned_size = (axes_size - 1) / ALIGN_SIZE * ALIGN_SIZE + ALIGN_SIZE, origin axis use SizeVar name
      const auto align_expr = StrAlign(axis->size->symbol_expr->Str(), std::to_string(axis_size_var->align));
      ATT_CHK_STATUS_RET(SetAxisArgExpr(axis->name, {TilingDataType::AXIS_ALIGNED_SIZE,
                                                     GetAxisAlignedSizeName(axis->name), align_expr}),
                         "Set aligned size of axis[%s] failed.", axis->name.c_str());
    }
  }
  return SUCCESS;
}

Status AxesTilingDataGen::AddAxesTailSizeAndLoopNum() {
  // axis_name->axis_base_size
  std::map<std::string, uint32_t> axes_names_to_base_sizes;
  for (const auto &axis : model_info_.arg_list) {
    // Only split can make tail size and loop num, INNER axis size provide split base size
    if (axis->axis_pos != AxisPosition::INNER) {
      continue;
    }
    if (axis->from_axis.size() != 1UL) {
      ATTLOGE(FAILED, "axis[%s] is inner axis should only has one from.", axis->name.c_str());
      return FAILED;
    }
    // 轴对应的BaseSize
    const auto axis_base_size = GetArgExpr(axis->name);
    ATT_CHECK_NOTNULL(axis_base_size, "Get axis[%s] base size failed.", axis->name.c_str());
    // 轴的TailSize = 父轴的BaseSize % 轴的BaseSize
    std::string parent_base_size;
    ATT_CHK_STATUS_RET(GetOneParentAxesTilingDataSize(axis->from_axis[0], parent_base_size),
                       "Get parent size failed of axis[%s]", axis->name.c_str());
    const auto axis_tail_size = StrCalcTail(parent_base_size, axis_base_size->Str());
    ATT_CHK_STATUS_RET(
        SetAxisArgExpr(axis->name, {TilingDataType::AXIS_TAIL_SIZE, GetAxisTailSizeName(axis->name), axis_tail_size}),
        "Set axis[%s] tail size failed", axis->name.c_str());
    // 轴的LoopNum = Ceil(父轴的BaseSize / 轴的BaseSize) = (父轴的BaseSize + 轴的BaseSize - 1) / 轴的BaseSize
    const auto axis_loop_num = StrCeilDiv(parent_base_size, axis_base_size->Str());
    ATT_CHK_STATUS_RET(
        SetAxisArgExpr(axis->name, {TilingDataType::AXIS_LOOP_NUM, GetAxisLoopNumName(axis->name), axis_loop_num}),
        "Set axis[%s] loop num failed", axis->name.c_str());
    ATTLOGD("Add axis[%s] args: tail_size[%s], loop_num[%s], parent_base_size[%s], axis_base_size[%s]",
            axis->name.c_str(), axis_tail_size.c_str(), axis_loop_num.c_str(), parent_base_size.c_str(),
            axis_base_size->Str().c_str());
  }
  return SUCCESS;
}

Status AxesTilingDataGen::AddSplitOuterAxisTailArgs() {
  for (const auto &axis : model_info_.arg_list) {
    if (axis->axis_pos != AxisPosition::INNER) {
      continue;
    }
    if (axis->from_axis.size() != 1UL) {
      ATTLOGE(FAILED, "axis[%s] is inner axis should only has one from.", axis->name.c_str());
      return FAILED;
    }
    // INNER axis should only has one parent axis
    std::string parents_size;
    ATT_CHK_STATUS_RET(GetOneParentAxesTilingDataSize(axis->from_axis[0], parents_size),
                       "Get parent size failed of axis[%s]", axis->name.c_str());
    ATTLOGD("INNER axis[%s] parent axis size[%zu] expr[%s] bind_multicore[%d] parent_axis->axis_type[%d]",
            axis->name.c_str(), axis->from_axis.size(), parents_size.c_str(), axis->bind_multicore,
            static_cast<int32_t>(axis->axis_pos));
    //  s1
    //   |
    //  /  \
    // s1B s1b(INNER)
    //      |
    //     /  \
    //   s1bT s1bt(INNER, match)
    // 过滤条件：父轴若存在tail_size，则可能会切出尾块，会生成对应参数
    for (const auto &parent_axis : axis->from_axis) {
      const auto parent_axis_tail_size = GetAxisTilingData(parent_axis->name, TilingDataType::AXIS_TAIL_SIZE);
      if (!parent_axis_tail_size.first.empty()) {
        // 轴对应的{外轴}Tail{切分类型}{轴}TailSize = {外轴}TailSize % {轴}BaseSize
        const auto axis_base_size = GetArgExpr(axis->name);
        ATT_CHECK_NOTNULL(axis_base_size, "Get axis[%s] size failed.", axis->name.c_str());
        const auto &axis_base_size_str = axis_base_size->Str();
        const auto tail_part_tail_size = StrCalcTail(parent_axis_tail_size.first, axis_base_size_str);
        ATT_CHK_STATUS_RET(
            SetAxisArgExpr(axis->name,
                           {TilingDataType::SPLIT_OUTER_AXIS_TAIL_TAIL_SIZE,
                            GetSplitTailPrefix(parent_axis->name, axis).append(kTailSizeSuffix), tail_part_tail_size}),
            "Set split outer axis tail tail size failed, axis[%s]", axis->name.c_str());
        // 轴对应的{外轴}Tail{切分类型}{轴}LoopNum = StrCeilDiv({外轴}TailSize / {轴}BaseSize)
        const auto tail_part_loop_num = StrCeilDiv(parent_axis_tail_size.first, axis_base_size_str);
        ATT_CHK_STATUS_RET(
            SetAxisArgExpr(axis->name,
                           {TilingDataType::SPLIT_OUTER_AXIS_TAIL_LOOP_NUM,
                            GetSplitTailPrefix(parent_axis->name, axis).append(kLoopNumSuffix), tail_part_loop_num}),
            "Set split outer axis tail loop num failed, axis[%s]", axis->name.c_str());
        ATTLOGD("Add parent axis[%s] tail block axis[%s] args: loop_num[%s], tail_size[%s]", parent_axis->name.c_str(),
                axis->name.c_str(), tail_part_loop_num.c_str(), tail_part_tail_size.c_str());
      }
    }
  }
  return SUCCESS;
}

std::vector<AxisTilingData> AxesTilingDataGen::GetAxisTilingData(const std::string &axis_name) const {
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
  ATTLOGD("Add tiling data axis[%s], type:%d, name:%s, expr:%s", axis_name.c_str(),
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
      const auto &annotation_iter = kTilingDataTypeToAnnotation.find(axis_tiling_data.arg_type);
      if (annotation_iter != kTilingDataTypeToAnnotation.cend()) {
        arg_annotation = annotation_iter->second;
      }
      tiling_data_names.emplace_back(axis_tiling_data.arg_name, arg_annotation);
    }
  }
  return tiling_data_names;
}

std::vector<std::pair<std::string, std::string>> AxesTilingDataGen::GetAxesTilingDataWithExpr() const {
  std::vector<std::pair<std::string, std::string>> tiling_datas_exprs;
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

std::vector<std::string> AxesTilingDataGen::GetTilingFuncImpl(const std::string &tiling_type) const {
  // gen axes tiling func impl
  std::vector<std::string> impl_codes;
  impl_codes.emplace_back(
      ("void Gencase") +
      (std::to_string(model_info_.tiling_case_id)).append("AxesTilingData(" + tiling_type + "& tiling_data) {"));
  // example: tiling_data.set_{{tiling_data_name}}(tiling_data_expr)
  for (const auto &tiling_code : GetAxesTilingDataWithExpr()) {
    impl_codes.emplace_back(("\ttiling_data.set_") + (tiling_code.first) + ("(") + (tiling_code.second) + (");"));
  }
  impl_codes.emplace_back("}\n");
  return impl_codes;
}

void AxesTilingDataGen::MakeSureParentAxesFirst() {
  std::vector<AttAxisPtr> ordered_axes;
  ordered_axes.reserve(model_info_.arg_list.size());
  for (const auto &axis : model_info_.arg_list) {
    ordered_axes.emplace_back(axis);
  }
  std::sort(ordered_axes.begin(), ordered_axes.end(),
            [](const AttAxisPtr &axis1, const AttAxisPtr &axis2) -> bool { return IsAxis1DependAxis2(axis1, axis2); });
  std::stringstream ss;
  for (const auto &ordered_axis : ordered_axes) {
    ordered_axes_names_.emplace_back(ordered_axis->name);
    ss << ordered_axis->name << " ";
  }
  ATTLOGD("Gen ordered(parent first order) axes[%s]", ss.str().c_str());
}

Status AxesTilingDataGen::Init() {
  // 添加轴size对齐表达式
  ATT_CHK_STATUS_RET(AddAxesAlignedSize(), "Add aligned sizes expr failed.");
  // 添加轴的tail_size和loop_num表达式
  ATT_CHK_STATUS_RET(AddAxesTailSizeAndLoopNum(), "Add axis tail sizes and loop num expr failed.");
  // 添加尾块的tail_size和尾块的loop_num表达式
  ATT_CHK_STATUS_RET(AddSplitOuterAxisTailArgs(), "Add axis split tail part tail size and loop num expr failed.");
  // make sure parent axes code is before child axes
  MakeSureParentAxesFirst();
  is_initialized_ = true;
  return SUCCESS;
}

std::string AxesTilingDataGen::GetTilingFuncInvoke() const {
  return "\t\tGencase" + std::to_string(model_info_.tiling_case_id) + "AxesTilingData(tiling_data);\n";
}

Expr AxesTilingDataGen::GetArgExpr(const std::string &axis_name) const {
  for (const auto &axis : model_info_.arg_list) {
    if (axis->name == axis_name) {
      if (!(axis->size == nullptr)) {
        return axis->size->symbol_expr;
      }
    }
  }
  return nullptr;
}

Status BlockDimTilingDataGen::Init() {
  ATT_CHK_STATUS_RET(AddUsedCoreNum());
  return SUCCESS;
}

Status BlockDimTilingDataGen::AddUsedCoreNum() {
  std::string used_core_num_str;
  constexpr char kNonBlockSplitCoreNum[] = "1";
  for (const auto &axis : model_info_.arg_list) {
    if (axis->bind_multicore && (axis->axis_pos == AxisPosition::INNER)) {
      if ((axes_tiling_data_gen_ == nullptr) || !axes_tiling_data_gen_->IsInitialized()) {
        ATTLOGE(FAILED, "Axes tiling data gen has not been init.");
        return FAILED;
      }
      const auto axis_loop_num = axes_tiling_data_gen_->GetAxisTilingData(axis->name, TilingDataType::AXIS_LOOP_NUM);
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
  SetTilingData(TilingDataType::USED_BLOCK_DIM, kBlockDim, used_core_num_str, tiling_data_map_);
  return SUCCESS;
}

std::vector<std::string> BlockDimTilingDataGen::GetTilingFuncImpl(const std::string &tiling_type) const {
  std::vector<std::string> impl_codes;
  impl_codes.emplace_back(
      ("void Gencase") +
      (std::to_string(model_info_.tiling_case_id)).append("GeneralTilingData(" + tiling_type + "& tiling_data) {"));
  // example: tiling_data.set_{{tiling_data_name}}(tiling_data_expr)
  for (const auto &tiling_code : tiling_data_map_) {
    impl_codes.emplace_back("\ttiling_data.set_" + (tiling_code.first) + ("(") + (tiling_code.second.second) + (");"));
  }
  impl_codes.emplace_back("}\n");
  return impl_codes;
}

std::string BlockDimTilingDataGen::GetTilingFuncInvoke() const {
  return "\t\tGencase" + std::to_string(model_info_.tiling_case_id) + "GeneralTilingData(tiling_data);\n";
}

std::string MemoryTilingDataGen::GenFuncImpl(const std::pair<std::string, Expr> &var_name_to_expr,
                                             const std::string &tiling_type) const {
  std::string func_impl;
  const auto &var_name = var_name_to_expr.first;
  const auto &var_expr = var_name_to_expr.second;
  func_impl += "  void Set" + var_name + "(" + tiling_type + " &tiling_data) {\n";
  std::set<std::string> define_vars;
  for (const auto &origin_var : var_expr->GetPrimaryArgs()) {
    if (var_expr == nullptr) {
      ATTLOGW("Container[%s] expr does't exist.", var_name.c_str());
      continue;
    }
    if ((origin_var->GetExprType() == ExprType::EXPR_CONSTANT) ||
        (define_vars.find(origin_var->Str()) != define_vars.cend())) {
      continue;
    }
    func_impl += "    const auto " + origin_var->Str() + " = tiling_data.get_" + origin_var->Str() + "();\n";
    define_vars.insert(origin_var->Str());
  }
  func_impl += "    tiling_data.set_" + var_name + "(" + var_expr->Str() + ");\n";
  func_impl += "  }\n";
  return func_impl;
}

std::string MemoryTilingDataGen::GenFuncInvoke(const std::string &var_name) const {
  return std::string("    Set") + var_name + "(tiling_data);\n";
}

Status MemoryTilingDataGen::Init() {
  // OptionParam
  for (const auto &container : model_info_.container_exprs) {
    SetTilingData(TilingDataType::BUFFER_SIZE, container.first, container.second->Str(), tiling_data_map_);
  }
  std::vector<std::string> tensors_name;
  for (const auto &tensor : model_info_.tensor_exprs) {
    SetTilingData(TilingDataType::TENSOR_SIZE, tensor.first, tensor.second->Str(), tiling_data_map_);
  }
  // GMSizeParam
  SetTilingData(TilingDataType::GM_SIZE, kGmSize, "", tiling_data_map_);
  for (uint32_t output_index = 0; output_index < model_info_.output_size; output_index++) {
    SetTilingData(TilingDataType::OUTPUT_GM_SIZE, "output" + std::to_string(output_index) + "_total_size", "",
                  tiling_data_map_);
    SetTilingData(TilingDataType::OUTPUT_SINGLE_CORE_SIZE,
                  "output" + std::to_string(output_index) + "_single_core_size", "", tiling_data_map_);
  }
  return SUCCESS;
}

std::vector<std::string> MemoryTilingDataGen::GetTilingFuncImpl(const std::string &tiling_type) const {
  std::vector<std::string> func_impls;
  for (const auto &container : model_info_.container_exprs) {
    func_impls.emplace_back(GenFuncImpl(container, tiling_type));
  }
  for (const auto &container : model_info_.tensor_exprs) {
    func_impls.emplace_back(GenFuncImpl(container, tiling_type));
  }
  const auto iter = model_info_.hardware_cons.find(HardwareDef::GM);
  if (iter != model_info_.hardware_cons.end()) {
    func_impls.emplace_back(GenFuncImpl({kGmSize, iter->second}, tiling_type));
  }
  return func_impls;
}

std::string MemoryTilingDataGen::GetTilingFuncInvoke() const {
  std::string func_invoke;
  for (const auto &container : model_info_.container_exprs) {
    func_invoke += GenFuncInvoke(container.first);
  }
  for (const auto &container : model_info_.tensor_exprs) {
    func_invoke += GenFuncInvoke(container.first);
  }
  const auto iter = model_info_.hardware_cons.find(HardwareDef::GM);
  if (iter != model_info_.hardware_cons.end()) {
    func_invoke += GenFuncInvoke(kGmSize);
  }
  return func_invoke;
}

Status AttrTilingDataGen::Init() {
  // AttrParams
  std::set<std::string> uniq_names;
  for (const auto &optional : model_info_.graph_input_infos.optional_atts) {
    const std::string var_name = optional.second.optional_name.empty() ? "optional_att" + std::to_string(optional.first)
                                                                       : optional.second.optional_name;
    uniq_names.insert(var_name);
  }
  for (const auto &name : uniq_names) {
    SetTilingData(TilingDataType::ATTR_PARAMS, name, "", tiling_data_map_);
  }
  return SUCCESS;
}

std::vector<std::string> TilingDataGenerator::GetTilingFuncImpl(const uint32_t tiling_key,
                                                                const TilingDataGenType tiling_data_gen_type) const {
  // gen axes tiling func impl
  std::vector<std::string> impl_codes;
  for (const auto &tiling_data_gen : GetTilingDataGens(tiling_key)) {
    if ((tiling_data_gen_type == TilingDataGenType::ALL_TILING_DATA_GEN) ||
        ((tiling_data_gen->GetTilingDataGenType() == tiling_data_gen_type) && (IsGenEnable(tiling_data_gen_type)))) {
      const auto &impl_code = tiling_data_gen->GetTilingFuncImpl(extra_info_config_.tiling_data_type_name);
      impl_codes.insert(impl_codes.end(), impl_code.cbegin(), impl_code.cend());
    }
  }
  return impl_codes;
}

std::string TilingDataGenerator::GetTilingFuncInvoke(const uint32_t tiling_key,
                                                     const TilingDataGenType tiling_data_gen_type) const {
  std::string invoke_code;
  for (const auto &tiling_data_gen : GetTilingDataGens(tiling_key)) {
    if ((tiling_data_gen_type == TilingDataGenType::ALL_TILING_DATA_GEN) ||
        ((tiling_data_gen->GetTilingDataGenType() == tiling_data_gen_type) && (IsGenEnable(tiling_data_gen_type)))) {
      invoke_code.append(tiling_data_gen->GetTilingFuncInvoke());
    }
  }
  return invoke_code;
}

Status TilingDataGenerator::Init() {
  // generate axes tiling data, such as loop num, tail size, tail block args.
  for (const auto &model_info : model_info_list_) {
    ATT_CHK_STATUS_RET(GenTilingData(model_info), "Generate tiling data failed, tiling_key[%u].",
                       model_info.tiling_case_id);
  }
  return SUCCESS;
}

Status TilingDataGenerator::GenTilingData(const ModelInfo &model_info) {
  const auto tiling_key = model_info.tiling_case_id;
  const auto &axes = model_info.arg_list;
  graphs_tiling_data_gens_[tiling_key] = {};
  // Init tiling data gen for axes
  auto axes_tiling_data_gen = MakeShared<AxesTilingDataGen>(model_info);
  ATT_CHECK_NOTNULL(axes_tiling_data_gen, "Init AxesTilingDataGen failed, tiling_key[%u].", tiling_key);
  ATT_CHK_STATUS_RET(axes_tiling_data_gen->Init());
  graphs_tiling_data_gens_[tiling_key].emplace_back(axes_tiling_data_gen);

  // Init tiling data gen for BlockDimTilingDataGen
  auto block_tiling_data_gen = MakeShared<BlockDimTilingDataGen>(axes_tiling_data_gen, model_info);
  ATT_CHECK_NOTNULL(block_tiling_data_gen, "Init BlockTilingDataGen failed, tiling_key[%u].", tiling_key);
  ATT_CHK_STATUS_RET(block_tiling_data_gen->Init());
  graphs_tiling_data_gens_[tiling_key].emplace_back(block_tiling_data_gen);

  // Init tiling data gen for MemoryTilingDataGen
  auto memory_tiling_data_gen = MakeShared<MemoryTilingDataGen>(model_info);
  ATT_CHECK_NOTNULL(memory_tiling_data_gen, "Init BlockTilingDataGen failed, tiling_key[%u].", tiling_key);
  ATT_CHK_STATUS_RET(memory_tiling_data_gen->Init());
  graphs_tiling_data_gens_[tiling_key].emplace_back(memory_tiling_data_gen);

  // Init tiling data gen for AttrTilingDataGen
  auto att_tiling_data_gen = MakeShared<AttrTilingDataGen>(model_info);
  ATT_CHECK_NOTNULL(att_tiling_data_gen, "Init AttrTilingDataGen failed, tiling_key[%u].", tiling_key);
  ATT_CHK_STATUS_RET(att_tiling_data_gen->Init());
  graphs_tiling_data_gens_[tiling_key].emplace_back(att_tiling_data_gen);
  return SUCCESS;
}

std::vector<std::pair<std::string, std::string>> TilingDataGenerator::GetTilingDataWithAnnotation(
    const uint32_t tiling_key, const TilingDataGenType tiling_data_gen_type) const {
  std::vector<std::pair<std::string, std::string>> res;
  const auto &iter = graphs_tiling_data_gens_.find(tiling_key);
  if (iter == graphs_tiling_data_gens_.cend()) {
    return res;
  }
  for (const auto &tiling_data_gen : iter->second) {
    ATTLOGI("GetTilingDataWithAnnotation tiling_data_gen_type[%d] gen_type[%d]",
            static_cast<int32_t>(tiling_data_gen_type), static_cast<int32_t>(tiling_data_gen->GetTilingDataGenType()));
    if (((tiling_data_gen_type == TilingDataGenType::ALL_TILING_DATA_GEN) ||
         (tiling_data_gen->GetTilingDataGenType() == tiling_data_gen_type)) &&
        (IsGenEnable(tiling_data_gen_type))) {
      const auto &data_with_annotation = tiling_data_gen->GetTilingDataWithAnnotation();
      res.insert(res.end(), data_with_annotation.cbegin(), data_with_annotation.cend());
      break;
    }
  }
  return res;
}

std::vector<TilingDataGenPtr> TilingDataGenerator::GetTilingDataGens(const uint32_t tiling_key) const {
  const auto &iter = graphs_tiling_data_gens_.find(tiling_key);
  if (iter != graphs_tiling_data_gens_.cend()) {
    return iter->second;
  }
  return std::vector<TilingDataGenPtr>{};
}

std::vector<std::pair<std::string, std::string>> TilingDataGenBase::GetTilingDataWithAnnotation() const {
  std::vector<std::pair<std::string, std::string>> tiling_data_names;
  for (const auto &tiling_data : tiling_data_map_) {
    std::string arg_annotation;
    const auto &annotation_iter = kTilingDataTypeToAnnotation.find(tiling_data.second.first);
    if (annotation_iter != kTilingDataTypeToAnnotation.cend()) {
      arg_annotation = annotation_iter->second;
    }
    tiling_data_names.emplace_back(tiling_data.first, arg_annotation);
  }
  return tiling_data_names;
}
}  // namespace att