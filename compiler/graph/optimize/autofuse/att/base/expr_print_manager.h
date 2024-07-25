/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================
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