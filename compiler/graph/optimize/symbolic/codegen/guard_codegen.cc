/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <fstream>
#include <securec.h>
#include <unordered_set>
#include <sys/syscall.h>
#include <sys/mman.h>
#include <vector>
#include "common/checker.h"
#include "attribute_group/attr_group_symbolic_desc.h"
#include "attribute_group/attr_group_shape_env.h"
#include "code_printer.h"
#include "mmpa/mmpa_api.h"
#include "graph/utils/file_utils.h"
#include "framework/common/types.h"
#include "mmpa/mmpa_api.h"
#include "guard_codegen.h"

namespace ge {
namespace {
const std::string kSymbolCheckSoName = "guard_check.so";
const std::string kSymbolCheckFileName = "guard_check.cc";
const std::string k2Space = "  ";
const char_t *kOppEnvName = "ASCEND_OPP_PATH";
constexpr uint32_t kMaxFileNameLen = 128U;
constexpr char_t const *kGuardCheckSoDataResult = "_guard_check_so_data";
constexpr size_t kConstLogHeaderLen = 100U;

Status GenCheckInfos(CodePrinter &printer, const std::vector<SymbolCheckInfo> &symbol_check_infos) {
  for (const auto &iter : symbol_check_infos) {
    printer.AddLine(k2Space + "if (!(" + std::string(iter.expr.Serialize().get()) + ")) {");
    printer.AddLine(k2Space + k2Space + "std::string msg = \"[" + iter.file + ":" + std::to_string(iter.line) +
                    "] Check Symbol Check Expression: " + std::string(iter.expr.Serialize().get()) + " failed.\";");
    printer.AddLine(k2Space + k2Space + "snprintf_s(reason, reason_size, reason_size - 1, msg.c_str());");
    printer.AddLine(k2Space + k2Space + "reason[reason_size - 1] = '\\0';");
    printer.AddLine(k2Space + k2Space + "return false;");
    printer.AddLine(k2Space + "}");
  }
  return SUCCESS;
}

void GenMathComputeFunc(CodePrinter &printer) {
  printer.AddLine(
      "#define Max(a, b) (std::max(static_cast<int64_t>(a), static_cast<int64_t>(b)))\n"
      "#define Min(a, b) (std::min(static_cast<int64_t>(a), static_cast<int64_t>(b)))\n"
      "#define Pow(a, b) (std::pow(static_cast<int64_t>(a), static_cast<int64_t>(b)))\n"
      "#define Exp(a) (std::exp(static_cast<int64_t>(a)))\n"
      "#define Log(a) (std::log(static_cast<int64_t>(a)))\n"
      "#define Ceiling(a) (std::ceil(static_cast<int64_t>(a)))\n"
      "#define Floor(a) (std::floor(static_cast<int64_t>(a)))\n"
      "#define Sqrt(a) (std::sqrt(static_cast<int64_t>(a)))\n"
      "#define Abs(a) (std::abs(static_cast<int64_t>(a)))\n"
      "#define Rational(a, b) (static_cast<double>(a) / static_cast<double>(b))\n");
  return;
}

Status GenGuardCheckFunc(CodePrinter &printer, ge::ShapeEnvAttr *shape_env_attr) {
  GE_ASSERT_NOTNULL(shape_env_attr);
  for (const auto &sym_to_source : shape_env_attr->GetAllSymbolToSourceRelation()) {
    printer.AddLine((k2Space + "int64_t " + std::string(sym_to_source.first.Serialize().get()) + " = " + "tensors[" +
                     std::to_string(sym_to_source.second.GetInputDataIdx()) + "].GetOriginShape().GetDim(" +
                     std::to_string(sym_to_source.second.GetDimIdx()) + ");"));
  }
  GE_ASSERT_SUCCESS(GenCheckInfos(printer, shape_env_attr->GetAllSymbolCheckInfos()));
  GE_ASSERT_SUCCESS(GenCheckInfos(printer, shape_env_attr->GetAllSymbolAssertInfos()));
  printer.AddLine(k2Space + "return true;");
  return SUCCESS;
}

Status GetOppPath(std::string &opp_path) {
  GELOGI("Enter get opp path schedule");
  char path_env[MMPA_MAX_PATH] = {'\0'};
  int32_t ret = mmGetEnv(kOppEnvName, path_env, MMPA_MAX_PATH);
  GE_ASSERT_TRUE(ret == EN_OK, "[Call][mmGetEnv] Failed to get env %s, ret %d.", kOppEnvName, ret);
  opp_path = path_env;
  std::string file_path = RealPath(opp_path.c_str());
  GE_ASSERT_TRUE(!file_path.empty(), "[Call][RealPath] File path %s is invalid.", opp_path.c_str());
  if (opp_path.back() != '/') {
    opp_path += '/';
  }
  GELOGI("Get opp path from env: %s", opp_path.c_str());
  return SUCCESS;
}

void DebugCodeGenResult(const CodePrinter &printer) {
  GELOGI("Guard Func Start:");
  auto msg = printer.GetOutputStr();
  size_t max_log_len = MSG_LENGTH - kConstLogHeaderLen;
  size_t current_index = 0U;
  while (current_index < msg.size()) {
    auto sub_str = msg.substr(current_index, max_log_len);
    GELOGI("%s", sub_str.c_str());
    current_index += max_log_len;
  }
  GELOGI("Guard Func End");
}

graphStatus CompileGuardCheckFunc(const CodePrinter &printer, const ComputeGraphPtr &graph) {
  // codegen
  // 1. dump code to file
  char_t file_path[kMaxFileNameLen] = {"\0"};
  auto src_fd = static_cast<int32_t>(syscall(__NR_memfd_create, kSymbolCheckFileName.c_str(), 0));
  mmWrite(src_fd, const_cast<char_t *>(printer.GetOutputStr().c_str()), printer.GetOutputStr().size());
  (void)lseek(static_cast<int32_t>(src_fd), 0, SEEK_SET);
  auto ret = snprintf_s(file_path, kMaxFileNameLen, kMaxFileNameLen - 1U, "/proc/self/fd/%d", src_fd);
  GE_ASSERT_TRUE(ret >= 0, "snprintf_s failed, ret: %d", ret);

  // 2. compile code to so
  char_t so_path[kMaxFileNameLen] = {"\0"};
  auto so_fd = static_cast<int32_t>(syscall(__NR_memfd_create, kSymbolCheckSoName.c_str(), 0));
  ret = snprintf_s(so_path, kMaxFileNameLen, kMaxFileNameLen - 1U, "/proc/self/fd/%d", so_fd);
  GE_ASSERT_TRUE(ret >= 0, "snprintf_s failed, ret: %d", ret);

  std::string opp_path;
  GE_ASSERT_SUCCESS(GetOppPath(opp_path), "Failed to get environment variable ASCEND_OPP_PATH, please set it.");
  std::string ascend_include = opp_path + "/../include/";

  std::string command = "g++ -shared -fPIC -o " + std::string(so_path) + " -I " + ascend_include + " -L c_sec" +
                        " -x c++ " + std::string(file_path);
  GELOGI("To compile guard_check.so, command: %s", command.c_str());
  GE_ASSERT_TRUE(system(command.c_str()) == 0, "Failed to compile guard_check.so");

  // 3. read so to graph
  std::ifstream file(so_path, std::ios::binary | std::ios::ate);
  GE_ASSERT_TRUE(file.is_open());
  std::streamsize file_size = file.tellg();
  file.seekg(0, std::ios::beg);
  std::vector<char_t> buffer(file_size);
  file.read(buffer.data(), file_size);
  GE_ASSERT_TRUE(AttrUtils::SetStr(graph, kGuardCheckSoDataResult, std::string(buffer.data(), buffer.size())));
  if (dlog_getlevel(GE_MODULE_NAME, nullptr) <= DLOG_INFO) {
    DebugCodeGenResult(printer);
  }
  // 4. close fd
  file.close();
  mmClose(src_fd);
  mmClose(so_fd);
  return GRAPH_SUCCESS;
}
}  // namespace

Status GuardCodegen::GuardFuncCodegenAndCompile(const ComputeGraphPtr &graph) const {
  GE_ASSERT_NOTNULL(graph);
  auto shape_env_attr = graph->GetAttrsGroup<ShapeEnvAttr>();
  GE_ASSERT_NOTNULL(shape_env_attr);
  CodePrinter printer;
  printer.AddLine("");
  printer.AddInclude("unordered_map");
  printer.AddInclude("string");
  printer.AddInclude("cmath");
  printer.AddInclude("algorithm");
  printer.AddInclude("iostream");
  printer.AddInclude("exe_graph/runtime/tensor.h");
  printer.AddInclude("securec.h");
  printer.AddNamespaceBegin("");
  GenMathComputeFunc(printer);
  printer.AddLine("using char_t = char;");
  printer.AddLine("extern \"C\"");
  printer.DefineFuncBegin("bool", "GuardCheckFunc",
                          "const gert::Tensor *tensors, size_t num_tensors, char_t *reason, size_t reason_size");
  GE_ASSERT_SUCCESS(GenGuardCheckFunc(printer, shape_env_attr));
  printer.DefineFuncEnd();
  printer.AddNamespaceEnd("");
  GE_ASSERT_SUCCESS(CompileGuardCheckFunc(printer, graph));
  return GRAPH_SUCCESS;
}
}  // namespace ge