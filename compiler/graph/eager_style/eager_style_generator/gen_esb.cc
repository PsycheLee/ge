/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/
#include <iostream>
#include <vector>
#include <experimental/filesystem>

#include "ge_ir_collector.h"
#include "utils.h"
#include "c_generator.h"
#include "cpp_generator.h"

namespace fs = std::experimental::filesystem;
namespace ge {
namespace es {
void HandleGenerationError(const std::string &reason, const OpDescPtr &op, CGenerator &c_gen, CppGenerator &cpp_gen,
                           std::unordered_map<std::string, std::vector<std::string>> &unsupported_reasons_to_ops) {
  unsupported_reasons_to_ops[reason].push_back(op->GetType());
  c_gen.ResetWhenGenFailed(op);
  cpp_gen.ResetWhenGenFailed(op);
}

void GenBody(CGenerator &c_gen, CppGenerator &cpp_gen,
             std::unordered_map<std::string, std::vector<std::string>> &unsupported_reasons_to_ops,
             size_t &supported_num) {
  auto env_opp_path = std::getenv("ASCEND_OPP_PATH");
  std::cout << "ASCEND_OPP_PATH is: " << env_opp_path << std::endl;
  auto all_ops = GeIrCollector::CollectAndCreateAllOps();
  std::cout << "Get ops num: " << all_ops.size() << std::endl;
  if (all_ops.empty()) {
    std::cerr << "ERROR: no ops to generate, please check the ops proto path constructed from env ASCEND_OPP_PATH:"
              << env_opp_path << std::endl;
    return;
  }
  std::sort(all_ops.begin(), all_ops.end(),
            [](const OpDescPtr &a, const OpDescPtr &b) { return a->GetType() < b->GetType(); });
  for (const auto &op : all_ops) {
    // 非空
    if (IsOpSkip(op->GetType())) {
      continue;
    }
    const char *reason = nullptr;
    if (!IsOpSupport(op, &reason)) {
      unsupported_reasons_to_ops[reason].push_back(op->GetType());
      continue;
    }
    try {
      /**
       * 需要处理如下几种场景：
       * 1. 单输入单输出
       * 2. 无输入
       * 3. 带属性
       * 4. 多输出
       * 5. 无输出
       * 6. 动态输入
       *
       * CPP， python要额外支持：
       * 1. 属性可以不填，则使用默认值
       * 2. optional输入可以不填
       *
       * 暂时不支持如下：
       * 1. 动态输出
       */
      c_gen.GenOp(op);
      cpp_gen.GenOp(op);
    } catch (const NotSupportException &e) {
      HandleGenerationError(e.what(), op, c_gen, cpp_gen, unsupported_reasons_to_ops);
      continue;
    } catch (const std::runtime_error &e) {
      HandleGenerationError(e.what(), op, c_gen, cpp_gen, unsupported_reasons_to_ops);
      continue;
    }
    ++supported_num;
  }
}

void Gen(CGenerator &c_gen, CppGenerator &cpp_gen) {
  std::unordered_map<std::string, std::vector<std::string>> unsupported_reasons_to_ops;
  size_t supported_num = 0U;
  GenBody(c_gen, cpp_gen, unsupported_reasons_to_ops, supported_num);
  std::cout << "Generate done, generated num " << supported_num << ", unsupported: " << std::endl;
  c_gen.GetHss() << std::endl << "/** Unsupported ops and reasons: " << std::endl;
  cpp_gen.GetHss() << std::endl << "/** Unsupported ops and reasons: " << std::endl;
  for (const auto &iter : unsupported_reasons_to_ops) {
    std::cout << iter.first << "(" << iter.second.size() << "): [";
    c_gen.GetHss() << " * " << iter.first << "(" << iter.second.size() << "): [";
    cpp_gen.GetHss() << " * " << iter.first << "(" << iter.second.size() << "): [";
    for (const auto &op : iter.second) {
      std::cout << op << ", ";
      c_gen.GetHss() << op << ", ";
      cpp_gen.GetHss() << op << ", ";
    }
    std::cout << ']' << std::endl;
    c_gen.GetHss() << ']' << std::endl;
    cpp_gen.GetHss() << ']' << std::endl;
  }
  c_gen.GetHss() << " */" << std::endl;
  cpp_gen.GetHss() << " */" << std::endl;
}

/**
 * 生成每个op的单独文件
 * @param output_dir 输出目录
 * @param c_gen C代码生成器
 * @param cpp_gen C++代码生成器
 */
void GeneratePerOpFiles(const std::string &output_dir, const CGenerator &c_gen, const CppGenerator &cpp_gen) {
  std::vector<std::string> op_types;
  op_types.reserve(c_gen.GetPerOpHeaders().size());
  for (const auto &kv : c_gen.GetPerOpHeaders()) {
    op_types.emplace_back(kv.first);
  }
  std::sort(op_types.begin(), op_types.end());

  // 生成C头文件和cc源文件
  for (const auto &op_type : op_types) {
    const auto &h_it = c_gen.GetPerOpHeaders().at(op_type);
    const auto &cc_it = c_gen.GetPerOpCCSources().at(op_type);

    const auto h_name = output_dir + CGenerator::PerOpHeaderFileName(op_type);
    const auto s_name = output_dir + CGenerator::PerOpSourceFileName(op_type);
    {
      std::ofstream f(h_name);
      f << h_it.str();
    }
    {
      std::ofstream f(s_name);
      f << cc_it.str();
    }
  }

  // 生成C++头文件
  for (const auto &kv : cpp_gen.GetPerOpHeaders()) {
    const auto &op_type = kv.first;
    const auto &ss = kv.second;
    const auto h_name = output_dir + CppGenerator::PerOpHeaderFileName(op_type);
    std::ofstream f(h_name);
    f << ss.str();
  }
}

/**
 * 生成聚合头文件
 * @param output_dir 输出目录
 * @param c_header_name C头文件名称
 * @param cpp_header_name C++头文件名称
 * @param c_gen C代码生成器
 * @param cpp_gen C++代码生成器
 */
void GenerateAggregateFiles(const std::string &output_dir, const std::string &c_header_name,
                            const std::string &cpp_header_name, CGenerator &c_gen, CppGenerator &cpp_gen) {
  std::vector<std::string> op_types;
  op_types.reserve(c_gen.GetPerOpHeaders().size());
  for (const auto &kv : c_gen.GetPerOpHeaders()) {
    op_types.emplace_back(kv.first);
  }
  std::sort(op_types.begin(), op_types.end());

  c_gen.GenAggregateIncludes(op_types);
  cpp_gen.GenAggregateIncludes(op_types);

  // 生成聚合头文件，直接使用传入的文件名
  auto GetAggregateHeaderFilePath = [](const std::string &dir, const std::string &filename) -> std::string {
    return dir + filename;
  };

  const std::string header_file_path = GetAggregateHeaderFilePath(output_dir, c_header_name);
  const std::string cpp_header_file_path = GetAggregateHeaderFilePath(output_dir, cpp_header_name);

  WriteOut(header_file_path.c_str(), c_gen.GetHss());
  WriteOut(cpp_header_file_path.c_str(), cpp_gen.GetHss());

  std::cout << "Generated aggregate files:" << std::endl;
  std::cout << "  C header: " << header_file_path << std::endl;
  std::cout << "  C++ header: " << cpp_header_file_path << std::endl;
}
}  // namespace es
}  // namespace ge

/**
 * 初始化代码生成器
 * @param module_name 模块名
 * @param h_guard_prefix 保护宏前缀
 * @return 初始化后的C和C++生成器
 */
std::pair<ge::es::CGenerator, ge::es::CppGenerator> InitializeGenerators(const std::string &module_name,
                                                                         const std::string &h_guard_prefix) {
  ge::es::CGenerator c_gen;
  ge::es::CppGenerator cpp_gen;

  c_gen.SetModuleName(module_name);
  cpp_gen.SetModuleName(module_name);

  c_gen.SetHGuardPrefix(h_guard_prefix);
  cpp_gen.SetHGuardPrefix(h_guard_prefix);

  return {std::move(c_gen), std::move(cpp_gen)};
}

/**
 * 生成聚合头文件头部
 * @param c_gen C代码生成器
 * @param cpp_gen C++代码生成器
 */
void GenerateAggregateHeaders(ge::es::CGenerator &c_gen, ge::es::CppGenerator &cpp_gen) {
  c_gen.GenAggregateHHead();
  const auto &c_header_name = c_gen.GetAggregateHFileName();
  cpp_gen.GenAggregateHHead(c_header_name);
}

/**
 * 处理输出目录路径并创建目录（如果不存在）
 * @param output_dir 输出参数，输出目录路径
 */
void ProcessOutputDirectory(std::string &output_dir) {
  // 确保输出目录以路径分隔符结尾
  if (output_dir.back() != '/' && output_dir.back() != '\\') {
    output_dir += "/";
  }

  // 检查输出目录是否存在，如果不存在则创建
  fs::path output_path(output_dir);
  if (!fs::exists(output_path)) {
    try {
      fs::create_directories(output_path);
      std::cout << "Created output directory: " << output_dir << std::endl;
    } catch (const fs::filesystem_error &e) {
      std::cerr << "Error creating output directory: " << output_dir << std::endl;
      std::cerr << "Error: " << e.what() << std::endl;
      output_dir = ge::es::kEsCodeGenDefaultOutputDir;
    }
  }

  std::cout << "Output directory: " << output_dir << std::endl;
}
/**
 * 执行完整的代码生成流程
 * @param output_dir 输出目录
 * @param c_gen C代码生成器
 * @param cpp_gen C++代码生成器
 */
void ExecuteCodeGeneration(const std::string &output_dir, ge::es::CGenerator &c_gen, ge::es::CppGenerator &cpp_gen) {
  // 生成所有算子的代码
  Gen(c_gen, cpp_gen);

  // 生成每个算子的单独文件
  GeneratePerOpFiles(output_dir, c_gen, cpp_gen);

  // 生成聚合头文件
  GenerateAggregateFiles(output_dir, c_gen.GetAggregateHFileName(), cpp_gen.GetAggregateHFileName(), c_gen, cpp_gen);

  std::cout << "Generated files in: " << output_dir << std::endl;
}

/**
 * 显示代码生成参数信息
 * @param module_name 模块名
 * @param h_guard_prefix 保护宏前缀
 */
void DisplayGenerationParameters(const std::string &module_name, const std::string &h_guard_prefix) {
  std::cout << "Module name: " << module_name << std::endl;
  if (!h_guard_prefix.empty()) {
    std::cout << "Header guard prefix: " << h_guard_prefix << std::endl;
  }
}

void GenEsImpl(const std::string &output_dir, const std::string &module_name, const std::string &h_guard_prefix) {
  // 1. 处理输出目录路径和创建目录
  std::string processed_output_dir = output_dir;
  ProcessOutputDirectory(processed_output_dir);

  // 2. 显示生成参数信息
  DisplayGenerationParameters(module_name, h_guard_prefix);

  // 3. 初始化代码生成器
  auto [c_gen, cpp_gen] = InitializeGenerators(module_name, h_guard_prefix);

  // 4. 生成聚合头文件头部
  GenerateAggregateHeaders(c_gen, cpp_gen);

  // 5. 执行完整的代码生成流程
  ExecuteCodeGeneration(processed_output_dir, c_gen, cpp_gen);
}
