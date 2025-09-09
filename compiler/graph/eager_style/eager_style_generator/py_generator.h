/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#ifndef AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_EAGER_STYLE_GRAPH_BUILDER_PY_GENERATOR_H_
#define AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_EAGER_STYLE_GRAPH_BUILDER_PY_GENERATOR_H_

#include "utils.h"
#include "generator_interface.h"
#include <sstream>
#include <unordered_map>
#include <string>
#include <vector>

namespace ge {
namespace es {

class PyGenerator : public ICodeGenerator {
 public:
  // TTODO 实现GenOp的完整逻辑
  void GenOp(const OpDescPtr &op) override {
    std::stringstream ss;
    GenHeader(ss);
    GenCopyright(ss, true);
    per_op_py_sources_[op->GetType()] = std::move(ss);
  }

  void ResetWhenGenFailed(const OpDescPtr &op) override {
    per_op_py_sources_.erase(op->GetType());
  }

  std::stringstream &GetAggregateContentStream() override {
    return aggregatess_;
  }

  std::string GetGeneratorName() const override {
    return "Python generator";
  }

  std::string GetAggregateFileName() const override {
    return "es_" + module_name_ + "_ops.py";
  }

  std::string GetCommentStart() const override {
    return "\"\"\"";
  }

  std::string GetCommentLinePrefix() const override {
    return " # ";
  }

  std::string GetCommentEnd() const override {
    return "\"\"\"";
  }

  void GenAggregateHeader() override {
    GenHeader(aggregatess_);
    GenCopyright(aggregatess_, true);
  }

  void GenAggregateIncludes(const std::vector<std::string> &op_types) override {
    for (const auto &op_type : op_types) {
      aggregatess_ << "from ." << MakePerOpFileName(op_type) << " import *" << std::endl;
    }
  }

  // 获取每个算子的Python源码
  const std::unordered_map<std::string, std::stringstream> &GetPerOpContents() const override {
    return per_op_py_sources_;
  }

  void GenPerOpFiles(const std::string &output_dir, const std::vector<std::string> &op_types) override {
    // 生成python源文件
    const auto &per_op_contents = GetPerOpContents();
    for (const auto &op_type : op_types) {
      if (per_op_contents.find(op_type) != per_op_contents.end()) {
        const std::string file_path = output_dir + GetPerOpFileName(op_type);
        std::ofstream file(file_path);
        file << per_op_contents.at(op_type).str();
        file.close();
      }
    }
  }

  // 设置模块名
  void SetModuleName(const std::string &module_name) {
    module_name_ = module_name;
  }
  // 生成每个算子的Python文件名
  std::string GetPerOpFileName(const std::string &op_type) const override {
    return MakePerOpFileName(op_type) + ".py";
  }

 private:
  // 不带扩展名
  std::string MakePerOpFileName(const std::string &op_type) const {
    return "es_" + op_type;
  }

  static void GenHeader(std::stringstream &ss) {
    ss << R"(#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -------------------------------------------------------------------
)" << std::endl;
  }

 private:
  std::string module_name_;
  std::stringstream aggregatess_;
  std::unordered_map<std::string, std::stringstream> per_op_py_sources_;
};

}  // namespace es
}  // namespace ge

#endif  // AIR_CXX_COMPILER_GRAPH_EAGER_STYLE_EAGER_STYLE_GRAPH_BUILDER_PY_GENERATOR_H_
