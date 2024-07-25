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

#ifndef EXPR_GEN_ARG_LIST_MANAGER_H_
#define EXPR_GEN_ARG_LIST_MANAGER_H_

#include <unordered_map>
#include <vector>
#include "parser/tuning_space.h"
#include "expr.h"
#include "log.h"

namespace att {
class ArgListManager {
public:
  static ArgListManager& GetInstance()
  {
    static ArgListManager arg_list_mgr;
    return arg_list_mgr;
  }

  // 按照目标名保存表达式
  Status SetArgExpr(const std::string &name, const Expr &e)
  {
    ATT_CHECK_NOTNULL(e, "Expr[%s] is nullptr.", name.c_str());
    if (arg_list_map_.find(name) == arg_list_map_.end()) {
      arg_list_map_[name] = e;
    }
    return SUCCESS;
  }

  // 添加表达式
  Status AddArgExpr(const std::string &name, const SizeInfo &size_info)
  {
    Expr arg;
    Expr cur_var;
    if (size_info.value > -1) {
      arg = IntImm(BIT_64, size_info.value);
      return SetArgExpr(name, arg);
    }
    if (size_info.nums.size() == 0U) {
      arg = UIntImm(BIT_32, 1U);
    } else {
      for (auto &num : size_info.nums) {
        cur_var = StringImm(num);
        SetArgExpr(num, cur_var);
        arg = UpdateExpr(arg, cur_var, OP_MUL);
      }
    }
    for (auto &den : size_info.dens) {
      cur_var = StringImm(den);
      SetArgExpr(den, cur_var);
      arg = UpdateExpr(arg, cur_var, OP_DIV);
    }
    return SetArgExpr(name, arg);
  }

  // 根据name查找表达式
  Expr GetArgExpr(const std::string &name)
  {
    if (arg_list_map_.find(name) != arg_list_map_.end()) {
      return arg_list_map_[name];
    }
    return nullptr;
  }
  
  Expr GetArgExpr(const std::vector<std::string> &names)
  {
    Expr cur_var = UIntImm(BIT_32, 1U);
    for (auto &name : names) {
      if (arg_list_map_.find(name) == arg_list_map_.end()) {
        return nullptr;
      }
      cur_var = UpdateExpr(arg_list_map_[name], cur_var, OP_MUL);
    }
    return cur_var;
  }

  // 获取所有表达式
  void GetArgList(std::vector<Expr> &arg_list)
  {
    for (const auto &arg : arg_list_map_) {
      if(arg.second != nullptr) {
        arg_list.emplace_back(arg.second);
      }
    }
  }

  Status GetArgList(const std::vector<std::string> &names, std::vector<Expr> &arg_list)
  {
    arg_list.clear();
    for (const auto &name : names) {
      if (arg_list_map_.find(name) == arg_list_map_.end()) {
        ATTLOGE("Variable [%s] has no expr.", name.c_str());
        return FAILED;
      }
      arg_list.emplace_back(arg_list_map_[name]);
    }
    return SUCCESS;
  }

  // 设置轴、buffer、queue、tensor size表达式
  Status LoadArgList(const TuningSpacePtr &tuning_space);

private:
  // size转为表达式，后续expr直接替代
  Status SizeInfoExpr(Expr &expr, const SizeInfo &size_info);

  // 设置tensor大小的表达式
  Status SetTensorSizeExpr(const std::vector<TensorPtr> &allocated_tensors);

private:
  ArgListManager() = default;
  ~ArgListManager() = default;
  std::unordered_map<std::string, Expr> arg_list_map_;
};
}

#endif