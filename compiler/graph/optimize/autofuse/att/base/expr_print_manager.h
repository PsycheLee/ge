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

#ifndef ATT_BASIC_EXPR_UTILS_MANAGER_H_
#define ATT_BASIC_EXPR_UTILS_MANAGER_H_
#include <map>
#include <string>
#include <vector>

#include "base/base_expr.h"

namespace att{
typedef std::string (*OpPrinter)(const std::vector<Expr>& args);

class ExprManager {
 public:
  static ExprManager& GetInstance()
  {
    static ExprManager instance;
    return instance;
  }
  
  void RegisterOpPrinter(const OperationType& opType, const OpPrinter& operation)
  {
    opPrinters_[opType] = operation;
  }

  void RegisterDefaultOpPrinter(const OperationType& opType, const OpPrinter& operation)
  {
    defaultOpPrinters_[opType] = operation;
  }

  OpPrinter GetPrinter(const OperationType& type)
  {
    auto printer = GetPrinterHelper(type, opPrinters_);
    if (printer == nullptr) {
      return GetPrinterHelper(type, defaultOpPrinters_);
    }
    return printer;
  }

 private:
  ExprManager() = default;
  ~ExprManager() = default;
  ExprManager(const ExprManager&) = delete;
  ExprManager& operator=(const ExprManager&) = delete;
  OpPrinter GetPrinterHelper(const OperationType op, const std::map<OperationType, OpPrinter>& printerMap)
  {
    if (printerMap.find(op) == printerMap.end()) {
      return nullptr;
    }
    return printerMap.at(op);
  }

  std::map<OperationType, OpPrinter> opPrinters_;
  std::map<OperationType, OpPrinter> defaultOpPrinters_;
};

class ExprManagerRegister
{
 public:
  ExprManagerRegister(const OperationType op, const OpPrinter& printer, bool isDefault)
  {
    if (!isDefault) {
      ExprManager::GetInstance().RegisterOpPrinter(op, printer);
    } else {
      ExprManager::GetInstance().RegisterDefaultOpPrinter(op, printer);
    }
  }

  ~ExprManagerRegister() = default;
};

#ifdef RUN_TEST
std::string PrintArgs(const std::vector<Expr>& args, const std::string& delim);
std::string DefaultAddPrinter(const std::vector<Expr>& args);
std::string DefaultMulPrinter(const std::vector<Expr>& args);
std::string DefaultMaxPrinter(const std::vector<Expr>& args);
std::string DefaultMinPrinter(const std::vector<Expr>& args);
std::string DefaultPowPrinter(const std::vector<Expr>& args);
std::string DefaultLogPrinter(const std::vector<Expr>& args);
#endif
} // namespace att

#define REGISTER_EXPR_DEFAULT_PRINTER(opType, funcName) \
  ExprManagerRegister register_##opType_default_##funcName(opType, funcName, true)
#define REGISTER_EXPR_PRINTER(opType, funcName) \
  ExprManagerRegister register_##opType##funcName(opType, funcName, false)
#endif  // ATT_BASIC_EXPR_UTILS_MANAGER_H_