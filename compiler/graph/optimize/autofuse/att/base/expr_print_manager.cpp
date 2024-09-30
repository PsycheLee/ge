/**
 * Copyright (C) Huawei Technologies Co., Ltd. 2024 All rights reserved.
 *
 * Licensed unde the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the license is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "base/expr_print_manager.h"

#include <set>
#include <symengine/basic.h>
#include <symengine/constants.h>
#include <symengine/rational.h>
#include <symengine/symengine_casts.h>

#include "base/att_const_values.h"

namespace att {
const std::string kPrintAdd = " + ";
const std::string kPrintSub = " - ";
const std::string kPrintMul = " * ";
const std::string kPrintDiv = " / ";
const std::string kPrintMod = " % ";
const std::string kPrintPow = "pow";
const std::string kPrintLog = "log";
const std::string kPrintMax = "Max";
const std::string kPrintMin = "Min";
const std::string kPrintExp = "exp";
const std::string kPrintSqrt = "sqrt";
const std::string kPrintCeil = "ceiling";
const std::string kPrintErr = "error";
const std::string kPrintDelim = ", ";
const std::string kPrintBracket_L = "(";
const std::string kPrintBracket_R = ")";


std::string PrintArgs(const std::vector<Expr> &args, const std::string &delim) {
  std::string res;
  std::set<std::string> arg_str_set;
  for (size_t i = 0u; i < args.size(); ++i) {
    arg_str_set.insert(args[i]->Str());
  }
  std::vector<std::string> arg_strs(arg_str_set.begin(), arg_str_set.end());
  for (size_t i = 0u; i < arg_strs.size(); ++i) {
    if (i > 0u) {
      res += delim + arg_strs[i];
      continue; 
    }
    res = arg_strs[i];
  }
  return res;
}

std::string DefaultCeilPrinter(const std::vector<Expr> &args) {
  return kPrintCeil + kPrintBracket_L + PrintArgs(args, kPrintDelim) + kPrintBracket_R;
}
REGISTER_EXPR_DEFAULT_PRINTER(OP_CEIL, DefaultCeilPrinter);

std::string DefaultAddPrinter(const std::vector<Expr> &args) {
  std::vector<Expr> positive_args;
  std::vector<Expr> negative_args;
  for (const auto &arg : args) {
    if (arg->GetOpType() == OperationType::OP_MUL) {
      if (arg->IsNegative()) {
        negative_args.push_back(Mul(arg, IntImm(kMinusOne)));
        continue;
      }
    }
    positive_args.push_back(arg);
  }
  std::string res_str = kPrintBracket_L;
  if (!positive_args.empty()) {
    res_str += PrintArgs(positive_args, kPrintAdd);
  }
  if (!negative_args.empty()) {
    res_str += kPrintSub;
    res_str += PrintArgs(negative_args, kPrintSub);
  }
  res_str += kPrintBracket_R;
  return res_str;
}
REGISTER_EXPR_DEFAULT_PRINTER(OP_ADD, DefaultAddPrinter);

std::string DefaultMulPrinter(const std::vector<Expr> &args) {
  // split mul to num and dens
  std::vector<Expr> positive_args;
  std::vector<Expr> negative_args;
  for (const auto &arg : args) {
    if (arg->GetOpType() == OperationType::OP_POW) {
      if (arg->IsNegative()) {
        negative_args.push_back(Div(IntImm(kConstOne), arg));
        continue;
      }
    }
    positive_args.push_back(arg);
  }
  std::string res_str = kPrintBracket_L;
  if (!positive_args.empty()) {
    res_str += PrintArgs(positive_args, kPrintMul);
  } else {
    res_str += std::to_string(kConstOne);
  }
  if (!negative_args.empty()) {
    res_str += kPrintDiv;
    res_str += kPrintBracket_L + PrintArgs(negative_args, kPrintMul) + kPrintBracket_R;
  }
  res_str += kPrintBracket_R;
  return res_str;
}
REGISTER_EXPR_DEFAULT_PRINTER(OP_MUL, DefaultMulPrinter);

std::string DefaultMaxPrinter(const std::vector<Expr> &args) {
  std::string res_str;
  if (args.size() >= kSizeTwo) {
    res_str = kPrintMax + kPrintBracket_L
              + args[0]->Str() + kPrintDelim + args[1]->Str()
              + kPrintBracket_R;
  }
  for (size_t i = kSizeTwo; i < args.size(); ++i) {
    res_str = kPrintMax + kPrintBracket_L
              + res_str + kPrintDelim + args[i]->Str()
              + kPrintBracket_R;
  }
  return res_str;
}
REGISTER_EXPR_DEFAULT_PRINTER(OP_MAX, DefaultMaxPrinter);

std::string DefaultMinPrinter(const std::vector<Expr> &args) {
  std::string res_str;
  if (args.size() >= kSizeTwo) {
    res_str = kPrintMin + kPrintBracket_L
              + args[0]->Str() + kPrintDelim + args[1]->Str()
              + kPrintBracket_R;
  }
  for (size_t i = kSizeTwo; i < args.size(); ++i) {
    res_str = kPrintMin + kPrintBracket_L
              + res_str + kPrintDelim + args[i]->Str()
              + kPrintBracket_R;
  }
  return res_str;
}
REGISTER_EXPR_DEFAULT_PRINTER(OP_MIN, DefaultMinPrinter);

std::string DefaultPowPrinter(const std::vector<Expr> &args) {
  const size_t base_idx = 0u;
  const size_t exp_idx = 1u;
  return kPrintPow + kPrintBracket_L
         + args[base_idx]->Str() + kPrintDelim + args[exp_idx]->Str()
         + kPrintBracket_R;
}
REGISTER_EXPR_DEFAULT_PRINTER(OP_POW, DefaultPowPrinter);

std::string DefaultLogPrinter(const std::vector<Expr> &args) {
  return kPrintLog + kPrintBracket_L + PrintArgs(args, kPrintDelim) + kPrintBracket_R;
}
REGISTER_EXPR_DEFAULT_PRINTER(OP_LOG, DefaultLogPrinter);

}  // namespace att