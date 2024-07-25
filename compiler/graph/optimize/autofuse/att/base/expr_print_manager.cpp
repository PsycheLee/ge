/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================
 */

#include "base/expr_print_manager.h"

#include <set>
#include <symengine/basic.h>
#include <symengine/constants.h>
#include <symengine/rational.h>
#include <symengine/symengine_casts.h>

#include "base/att_const_values.h"

namespace att {
const std::string g_print_add = " + ";
const std::string g_print_sub = " - ";
const std::string g_print_mul = " * ";
const std::string g_print_div = " / ";
const std::string g_print_mod = " % ";
const std::string g_print_pow = "pow";
const std::string g_print_log = "log";
const std::string g_print_max = "max";
const std::string g_print_min = "min";
const std::string g_print_exp = "exp";
const std::string g_print_sqrt = "sqrt";
const std::string g_print_err = "error";
const std::string g_print_delim = ", ";
const std::string g_print_bracket_L = "(";
const std::string g_print_bracket_R = ")";


std::string PrintArgs(const std::vector<Expr>& args, const std::string& delim)
{
  std::string res;
  std::set<std::string> arg_str_set;
  for (size_t i = 0; i < args.size(); ++i) {
    arg_str_set.insert(args[i]->Str());
  }
  std::vector<std::string> arg_strs(arg_str_set.begin(), arg_str_set.end());
  for (size_t i = 0; i < arg_strs.size(); ++i) {
    if (i > 0) {
      res += delim + arg_strs[i];
      continue; 
    }
    res = arg_strs[i];
  }
  return res;
}

std::string DefaultAddPrinter(const std::vector<Expr>& args)
{
  std::vector<Expr> positive_args;
  std::vector<Expr> negative_args;
  for (const auto& arg : args) {
    if (arg->GetOpType() == OperationType::OP_MUL) {
      if (arg->IsNegative()) {
        negative_args.push_back(Mul(arg, IntImm(g_minus_one)));
        continue;
      }
    }
    positive_args.push_back(arg);
  }
  std::string res_str = g_print_bracket_L;
  if (!positive_args.empty()) {
    res_str += PrintArgs(positive_args, g_print_add);
  }
  if (!negative_args.empty()) {
    res_str += g_print_sub;
    res_str += PrintArgs(negative_args, g_print_sub);
  }
  res_str += g_print_bracket_R;
  return res_str;
}
REGISTER_EXPR_DEFAULT_PRINTER(OP_ADD, DefaultAddPrinter);

std::string DefaultMulPrinter(const std::vector<Expr>& args)
{
  // split mul to num and dens
  std::vector<Expr> positive_args;
  std::vector<Expr> negative_args;
  for (const auto& arg : args) {
    if (arg->GetOpType() == OperationType::OP_POW) {
      if (arg->IsNegative()) {
        negative_args.push_back(Div(IntImm(g_const_one), arg));
        continue;
      }
    }
    positive_args.push_back(arg);
  }
  std::string res_str = g_print_bracket_L;
  if (!positive_args.empty()) {
    res_str += PrintArgs(positive_args, g_print_mul);
  } else {
    res_str += std::to_string(g_const_one);
  }
  if (!negative_args.empty()) {
    res_str += g_print_div;
    res_str += g_print_bracket_L + PrintArgs(negative_args, g_print_mul) + g_print_bracket_R;
  }
  res_str += g_print_bracket_R;
  return res_str;
}
REGISTER_EXPR_DEFAULT_PRINTER(OP_MUL, DefaultMulPrinter);

std::string DefaultMaxPrinter(const std::vector<Expr>& args)
{
  std::string res_str;
  if (args.size() >= g_size_two) {
    res_str = g_print_max + g_print_bracket_L
              + args[0]->Str() + g_print_delim + args[1]->Str()
              + g_print_bracket_R;
  }
  for (size_t i = g_size_two; i < args.size(); ++i) {
    res_str = g_print_max + g_print_bracket_L
              + res_str + g_print_delim + args[i]->Str()
              + g_print_bracket_R;
  }
  return res_str;
}
REGISTER_EXPR_DEFAULT_PRINTER(OP_MAX, DefaultMaxPrinter);

std::string DefaultMinPrinter(const std::vector<Expr>& args)
{
  std::string res_str;
  if (args.size() >= g_size_two) {
    res_str = g_print_min + g_print_bracket_L
              + args[0]->Str() + g_print_delim + args[1]->Str()
              + g_print_bracket_R;
  }
  for (size_t i = g_size_two; i < args.size(); ++i) {
    res_str = g_print_min + g_print_bracket_L
              + res_str + g_print_delim + args[i]->Str()
              + g_print_bracket_R;
  }
  return res_str;
}
REGISTER_EXPR_DEFAULT_PRINTER(OP_MIN, DefaultMinPrinter);

std::string DefaultPowPrinter(const std::vector<Expr>& args)
{
  const size_t base_idx = 0;
  const size_t exp_idx = 1;
  return g_print_pow + g_print_bracket_L
         + args[base_idx]->Str() + g_print_delim + args[exp_idx]->Str()
         + g_print_bracket_R;
}
REGISTER_EXPR_DEFAULT_PRINTER(OP_POW, DefaultPowPrinter);

std::string DefaultLogPrinter(const std::vector<Expr>& args)
{
  return g_print_log + g_print_bracket_L + PrintArgs(args, g_print_delim) + g_print_bracket_R;
}
REGISTER_EXPR_DEFAULT_PRINTER(OP_LOG, DefaultLogPrinter);

}  // namespace att