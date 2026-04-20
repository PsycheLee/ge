/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "codegen.h"

#include <sstream>
#include <fstream>

#include "codegen_kernel.h"
#include "codegen_tiling_data.h"
#include "ascir_utils.h"
#include "common_utils.h"
#include "common/ge_common/debug/log.h"
#include "codegen_infershape.h"

using namespace codegen;

namespace {
constexpr uint32_t ELEMENTS_PER_LINE = 20;
constexpr size_t kMaxUnfoldedIoNum = 64U;
constexpr size_t kKernelMaxIoNum = 190U;

const std::string kKernelTaskTypeAIVOnly = "KERNEL_TYPE_AIV_ONLY";
const std::string kKernelTaskTypeMixAIVOneZero = "KERNEL_TYPE_MIX_AIV_1_0";
const std::string kKernelTaskTypeAICOnly = "KERNEL_TYPE_AIC_ONLY";
const std::string kKernelTaskTypeMixAICOneTwo = "KERNEL_TYPE_MIX_AIC_1_2";

// Include path prefixes to be removed
const std::string kBasicApiInclude = "#include \"basic_api/";
const std::string kAdvApiInclude = "#include \"adv_api/";
const std::string kMicroApiInclude = "#include \"micro_api/";
const std::string kSimtApiInclude = "#include \"simt_api/";
const std::string kUtilsStdInclude = "#include \"utils/std/";

std::string GetKernelTaskType(const ascir::FusedScheduledResult &schedule_results) {
  if (ascgen_utils::IsJustCubeFixpip(schedule_results)) {
    return kKernelTaskTypeAICOnly;
  } else if (ascgen_utils::IsCubeFusedScheduled(schedule_results)) {
    return kKernelTaskTypeMixAICOneTwo;
  }
  return schedule_results.workspace_nodes.size() != 0 ? kKernelTaskTypeMixAIVOneZero : kKernelTaskTypeAIVOnly;
}

std::string RemoveAutoFuseTilingHeadGuards(const std::string &input) {
  std::istringstream iss(input);
  std::ostringstream oss;
  std::string line;

  while (std::getline(iss, line)) {
    // 如果当前行不包含 guard_token，则保留
    if (line.find(kTilingHeadGuard) == std::string::npos) {
      oss << line << "\n";
    }
  }

  return oss.str();
}

Status CombineTilings(const std::map<std::string, std::string> &tiling_file_name_to_content, std::string &result) {
  GE_CHK_BOOL_RET_STATUS(tiling_file_name_to_content.find(kTilingHeadIdentify) != tiling_file_name_to_content.end(), ge::FAILED,
                         "tiling_file_name_to_content has no tiling head");
  result += RemoveAutoFuseTilingHeadGuards(tiling_file_name_to_content.at(kTilingHeadIdentify));  // 删除头文件的宏保护，cpp文件不需要

  // 遍历所有非 TilingHead 和 TilingData 的条目，去掉第一行后拼接
  for (const auto &[key, value] : tiling_file_name_to_content) {
    if (key == kTilingHeadIdentify || key.find(kTilingDataIdentify) != std::string::npos) {
      continue;
    }

    // 查找并跳过第一行头文件行
    size_t include_pos = value.find(kTilingHeadInclude);
    if (include_pos != std::string::npos) {
      // 找到 include 行，跳过它，并去掉后面的换行符
      size_t content_start = include_pos + kTilingHeadInclude.length();
      while (content_start < value.size() && (value[content_start] == '\n' || value[content_start] == '\r')) {
        content_start++;
      }
      result += value.substr(content_start);
    } else {
      // 如果没有 include 行，直接拼接整个内容
      result += value;
    }

    if (!result.empty() && result.back() != '\n') {
      result += '\n';
    }
  }

  return ge::SUCCESS;
}

std::string FormatIndentation(const std::string &code) {
  std::istringstream iss(code);
  std::ostringstream oss;
  std::string line; 
  int indent_level = 0;
  bool in_line_comment = false;
  bool in_block_comment = false;
  bool in_string = false;
  char string_char = '\0';
  
  while (std::getline(iss, line)) {
    if (line.empty() || line.find_first_not_of(" \t\r\n") == std::string::npos) {
      oss << "\n";
      continue;
    }
    
    in_line_comment = false;
    int open_braces = 0;
    int close_braces = 0;
    int line_starts_close_braces = 0;
    bool has_preprocessor = false;
    bool line_starts_with_close_brace = true;
    
    // 扫描：分别统计开括号和闭括号
    for (size_t i = 0; i < line.length(); ++i) {
      char c = line[i];
      char next_c = (i + 1 < line.length()) ? line[i + 1] : '\0';
      
      if (!in_block_comment && !in_line_comment) {
        if (!in_string && (c == '"' || c == '\'')) {
          in_string = true;
          string_char = c;
        } else if (in_string && c == string_char && (i == 0 || line[i-1] != '\\')) {
          in_string = false;
        }
      }
      
      if (!in_string && !in_block_comment && !in_line_comment) {
        if (c == '/' && next_c == '/') {
          in_line_comment = true;
          break;
        } else if (c == '/' && next_c == '*') {
          in_block_comment = true;
          i++;
          continue;
        }
      } else if (in_block_comment && c == '*' && next_c == '/') {
        in_block_comment = false;
        i++;
        continue;
      }
      
      if (!in_string && !in_block_comment && !in_line_comment) {
        if (line_starts_with_close_brace && !std::isspace(c) && (c != '}')) {
          line_starts_with_close_brace = false;
        }
        if (c == '{') {
          open_braces++;
        }
        else if (c == '}') {
          close_braces++;
          if (line_starts_with_close_brace) {
              line_starts_close_braces++;
          }
        } 
      }
      
      if (!in_string && !in_block_comment && !in_line_comment && 
        i == line.find_first_not_of(" \t") && c == '#') {
        has_preprocessor = true;
      }
    }
    
    std::string trimmed = line;
    trimmed.erase(0, trimmed.find_first_not_of(" \t"));
    
    if (has_preprocessor) {
      oss << trimmed << "\n";
      continue;
    }
    
    // 计算当前行的缩进
    int current_indent = indent_level;
    
    // 如果行首有闭括号，先减少缩进（用于当前行）
    if (line_starts_close_braces > 0) {
      current_indent = std::max(0, indent_level - line_starts_close_braces);
    }
    
    // 输出当前行
    oss << std::string(current_indent * 4, ' ') << trimmed << "\n";
    
    // 更新下一行的缩进：先减去闭括号，再加上开括号
    indent_level = indent_level - close_braces + open_braces;
    indent_level = std::max(0, indent_level);
  }
  
  return oss.str();
}

}  // namespace

std::string RemoveSubDirInclude(const std::string& kernel_str) {
  std::string result = R"(
#include "kernel_operator.h"
)";
  std::stringstream ss(kernel_str);
  std::string line;
  while (std::getline(ss, line)) {
    auto shouldRemove = [&line]() {
      return line.compare(0, kBasicApiInclude.size(), kBasicApiInclude) == 0 ||
             line.compare(0, kAdvApiInclude.size(), kAdvApiInclude) == 0 ||
             line.compare(0, kMicroApiInclude.size(), kMicroApiInclude) == 0 ||
             line.compare(0, kSimtApiInclude.size(), kSimtApiInclude) == 0 ||
             line.compare(0, kUtilsStdInclude.size(), kUtilsStdInclude) == 0;
    };
    if (!shouldRemove()) {
      result += line + "\n";
    }
  }
  return result;
}

Codegen::Codegen(const CodegenOptions &options)
    : tiling_lib_(options.tiling_lib_path, options.tiling_lib_codegen_symbol),
      using_att_calc_qbt_size_(options.using_att_calc_qbt_size) {}

Status Codegen::Generate(const ascir::FusedScheduledResult &fused_schedule_result, CodegenResult &result) const {
  // fot UT/ST shape info stub
  std::map<std::string, std::string> shape_info;
  return this->Generate(shape_info, fused_schedule_result, result);
}

// inductor路径不做tiling func文件拆分,把拆分的文件合一
Status Codegen::GenerateForInductor(const ascir::FusedScheduledResult &fused_schedule_result,
                                    CodegenResult &result) const {
  GE_CHK_STATUS_RET(GenerateKernel(fused_schedule_result, result.kernel, result.headers, true), "Codegen generate kernel failed");
  result.tiling_data = GenerateTilingData(fused_schedule_result);
  std::map<std::string, std::string> tiling_file_name_to_content;
  GE_CHK_STATUS_RET(GenerateTilingForInductor(fused_schedule_result, tiling_file_name_to_content));
  GE_CHK_STATUS_RET(CombineTilings(tiling_file_name_to_content, result.tiling));
  return ge::SUCCESS;
}

Status Codegen::Generate(const std::map<std::string, std::string> &shape_info,
                         const ascir::FusedScheduledResult &fused_schedule_result, CodegenResult &result) const {
  GE_CHK_STATUS_RET(GenerateKernel(fused_schedule_result, result.kernel, result.headers, false), "Codegen generate kernel failed");
  result.tiling_data = GenerateTilingData(fused_schedule_result);
  std::map<std::string, std::string> tiling_file_name_to_content;
  GE_CHK_STATUS_RET(GenerateTiling(fused_schedule_result, shape_info, "", "0", tiling_file_name_to_content));
  GE_CHK_STATUS_RET(CombineTilings(tiling_file_name_to_content, result.tiling));

  return ge::SUCCESS;
}

std::string Codegen::GenerateTilingData(const ascir::FusedScheduledResult &fused_schedule_result) const {
  std::stringstream ss;
  ss << TilingData("Autofuse").Generate(fused_schedule_result);
  return ss.str();
}

Status Codegen::GenerateTilingForInductor(
    const ascir::FusedScheduledResult &fused_schedule_result,
    std::map<std::string, std::string> &tiling_file_name_to_content) const {
  tiling_file_name_to_content = this->tiling_lib_.GenerateForInductor(fused_schedule_result);
  for (const auto &pair : tiling_file_name_to_content) {
    GE_CHK_BOOL_RET_STATUS(pair.second != ascgen_utils::INVALID_TILING, ge::FAILED, "tilings(%s) is invalid",
                           pair.second.c_str());
  }
  return ge::SUCCESS;
}

std::map<std::string, std::string> Codegen::GenerateTilingForInductor(
    const ascir::FusedScheduledResult &fused_schedule_result) const {
  std::map<std::string, std::string> tiling_file_name_to_content;
  (void)GenerateTilingForInductor(fused_schedule_result, tiling_file_name_to_content);
  return tiling_file_name_to_content;
}

Status Codegen::GenerateTiling(
    const ascir::FusedScheduledResult &fused_schedule_result,
    const std::map<std::string, std::string> &shape_info, const std::string &pgo_dir,
    const std::string &core_num,
    std::map<std::string, std::string> &tiling_file_name_to_content) const {
  tiling_file_name_to_content = this->tiling_lib_.Generate(fused_schedule_result, shape_info, pgo_dir, core_num);
  for (const auto &pair : tiling_file_name_to_content) {
    GE_CHK_BOOL_RET_STATUS(pair.second != ascgen_utils::INVALID_TILING, ge::FAILED, "tilings(%s) is invalid",
                           pair.second.c_str());
  }
  return ge::SUCCESS;
}

std::map<std::string, std::string> Codegen::GenerateTiling(
    const ascir::FusedScheduledResult &fused_schedule_result,
    const std::map<std::string, std::string> &shape_info, const std::string &pgo_dir,
    const std::string &core_num) const {
  std::map<std::string, std::string> tiling_file_name_to_content;
  (void)GenerateTiling(fused_schedule_result, shape_info, pgo_dir, core_num, tiling_file_name_to_content);
  return tiling_file_name_to_content;
}

std::string Codegen::GenerateInferShape(const std::vector<std::vector<std::string>> &symbol_shape_str,
                                        const std::map<std::string, string> &shape_info) const {
  InfershapeGen gen;
  return gen.GenInferShapeFunc(symbol_shape_str, shape_info);
}

std::string Codegen::GeneratorPgo(const ascir::FusedScheduledResult &fused_schedule_result, const std::string &pgo_dir) const {
  return this->tiling_lib_.GenerateForPgo(fused_schedule_result, pgo_dir);
}

Status Codegen::GenerateKernel(const ascir::FusedScheduledResult &fused_schedule_result, std::string &result,
                               std::map<std::string, std::string> &headers, bool is_inductor) const {
  const auto io_num = fused_schedule_result.input_nodes.size() + fused_schedule_result.output_nodes.size();
  bool use_list_tensor = io_num >= kMaxUnfoldedIoNum;
  CodegenConfig config = {is_inductor, using_att_calc_qbt_size_};
  if (is_inductor) {
    use_list_tensor = false;
    GE_ASSERT_TRUE(io_num < kKernelMaxIoNum, "Too many io, io num is %zu", io_num);
  }
  std::string graph_name = ascgen_utils::GenValidName(fused_schedule_result.fused_graph_name.GetString());
  GELOGI("kernel_name = %s, num_inputs = %zu, num_outputs = %zu, use list tensor desc = %d", graph_name.c_str(),
         fused_schedule_result.input_nodes.size(), fused_schedule_result.output_nodes.size(),
         static_cast<int32_t>(use_list_tensor));
  std::stringstream ss;
  std::string kernel_task_type = GetKernelTaskType(fused_schedule_result);
  ss << Kernel::IncludeAndDefines(fused_schedule_result, kernel_task_type, headers, use_list_tensor, is_inductor);
  GE_CHK_STATUS_RET(Kernel::GenKernelFuncByTilingKey(fused_schedule_result, ss, headers, use_list_tensor, config,
                    kernel_task_type), "Generate kernel func by tiling_key failed.");
  if (is_inductor) {
    ss << Kernel::GenKernelFuncCallForInductor(fused_schedule_result);
  }
  result = FormatIndentation(ss.str());
  return ge::SUCCESS;
}

std::string Codegen::GenGetKernelAndJson(const std::string &kernel_path, const std::string &json_path) const {
  // 当前只获取kernel，后续计划json也会打包起来
  (void)json_path;
  std::stringstream ss;
  std::string real_kernel_path;
  if (!ascgen_utils::GetRealPath(kernel_path, real_kernel_path)) {
    GELOGE(ge::FAILED, "kernel_path::%s realpath failed", kernel_path.c_str());
    return "";
  }
  std::ifstream kernel_file(real_kernel_path, std::ios::binary | std::ios::ate);
  if (!kernel_file.is_open()) {
    GELOGE(ge::FAILED, "kernel_path::%s open failed", kernel_path.c_str());
    return "";
  }

  std::streamsize kernel_file_size = kernel_file.tellg();
  kernel_file.seekg(0, std::ios::beg);
  std::vector<uint8_t> kernel_data(kernel_file_size);
  kernel_file.read(reinterpret_cast<char *>(kernel_data.data()), kernel_file_size);
  kernel_file.close();

  ss << "#include <cstdint>" << std::endl;
  ss << "#include <cstring>" << std::endl;
  ss << "#include <vector>" << std::endl;
  ss << "extern \"C\" void GetKernelBin(std::vector<char> &kernel_bin) {" << std::endl;
  if (kernel_file_size == 0) {
    ss << "  std::vector<uint8_t> temp_kernel = {};" << std::endl;
    ss << "  return;" << std::endl;
  } else {
    ss << "  std::vector<uint8_t> temp_kernel = {";
    for (uint32_t i = 0; i < kernel_file_size; i++) {
      if (i % ELEMENTS_PER_LINE == 0) {
        ss << std::endl << "    ";
      }
      ss << std::to_string(kernel_data[i]) << ", ";
    }
    ss << "};" << std::endl;

    ss << "  kernel_bin.resize(temp_kernel.size());" << std::endl;
    ss << "  std::memcpy(kernel_bin.data(), temp_kernel.data(), temp_kernel.size() * sizeof(uint8_t));" << std::endl;
  }
  ss << "}";
  return ss.str();
}
