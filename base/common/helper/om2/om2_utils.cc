/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include <regex>
#include "om2_utils.h"
#include "mmpa/mmpa_api.h"
#include "common/ge_common/debug/ge_log.h"
#include "common/checker.h"
#include "graph_metadef/graph/utils/file_utils.h"

namespace ge {
namespace {
const std::regex kSafePathRegex(R"(^(?!.*\.{2})[A-Za-z0-9./+\-_]+$)");  // 允许字母、数字、_ / . -, 但禁止..
thread_local uint32_t om2_workdir_count = 0U;
Status GetWorkspaceBaseDir(std::string &base_dir) {
  base_dir.clear();
  GE_ASSERT_SUCCESS(ge::GetAscendWorkPath(base_dir));
  if (base_dir.empty()) {
    const ge::char_t *path_env = nullptr;
    MM_SYS_GET_ENV(MM_ENV_HOME, path_env);
    GE_ASSERT_NOTNULL(path_env);
    GE_ASSERT_TRUE(strnlen(path_env, static_cast<size_t>(MMPA_MAX_PATH)) > 0U);
    const std::string file_path = ge::RealPath(path_env);
    GE_ASSERT_TRUE(!file_path.empty());
    base_dir = file_path;
  }
  if (base_dir.back() != '/') {
    base_dir += '/';
  }
  return ge::GRAPH_SUCCESS;
}

Status GetOm2WorkspaceDir(std::string &ws_dir) {
  GE_ASSERT_SUCCESS(GetWorkspaceBaseDir(ws_dir));
  constexpr uint32_t kReservedPathLength = 128U;
  ws_dir.reserve(ws_dir.size() + kReservedPathLength);

  ws_dir.append(".ascend_temp/.tmp_om2_workspace/")
      .append(std::to_string(mmGetPid()))
      .append("_")
      .append(std::to_string(mmGetTid()))
      .append("_")
      .append(std::to_string(om2_workdir_count++))
      .append("/");

  GELOGI("om2 workspace dir is %s", ws_dir.c_str());
  return ge::GRAPH_SUCCESS;
}

bool CheckPathInCmdIsValid(const std::string &so_path, const std::vector<std::string> &file_paths,
                           const std::string &ascend_include_path, const std::string &pkg_inc_path) {
  for (auto &path : file_paths) {
    if (!std::regex_match(path, kSafePathRegex)) {
      return false;
    }
  }
  return std::regex_match(so_path, kSafePathRegex) && std::regex_match(ascend_include_path, kSafePathRegex) &&
         std::regex_match(pkg_inc_path, kSafePathRegex);
}

}  // namespace
Status Om2Utils::GetAscendHomePath(std::string &home_path) {
  const char_t *path_env = nullptr;
  MM_SYS_GET_ENV(MM_ENV_ASCEND_HOME_PATH, path_env);
  GE_ASSERT_TRUE(path_env != nullptr, "[Call][MM_SYS_GET_ENV] Failed to get env ASCEND_HOME_PATH.");
  home_path = path_env;
  std::string file_path = RealPath(home_path.c_str());
  GE_ASSERT_TRUE(!file_path.empty(), "[Call][RealPath] File path %s is invalid.", home_path.c_str());
  if (home_path.back() != '/') {
    home_path += '/';
  }
  GELOGI("Get ascend home path from env: %s", home_path.c_str());
  return SUCCESS;
}

Status Om2Utils::CreateOm2WorkspaceDir(std::string &ws_dir) {
  GE_ASSERT_SUCCESS(GetOm2WorkspaceDir(ws_dir));
  if (mmAccess2(ws_dir.c_str(), M_F_OK) == EN_OK) {
    GELOGI("[OM2] Temporary workspace %s is not empty, will be removed.", ws_dir.c_str());
    GE_ASSERT_TRUE(mmRmdir(ws_dir.c_str()) == 0, "[OM2] Failed to remove dir:%s.", ws_dir.c_str());
  }
  GE_ASSERT_TRUE(ge::CreateDir(ws_dir) == 0, "Failed to create om2 work dir: [%s].", ws_dir.c_str());
  return ge::GRAPH_SUCCESS;
}

Status Om2Utils::RmOm2WorkspaceDir(const std::string &ws_dir) {
  GELOGD("Start to remove workspace dir %s", ws_dir.c_str());
  if (!ws_dir.empty()) {
    GE_ASSERT_TRUE(mmRmdir(ws_dir.c_str()) == 0, "remove dir [%s] failed!", ws_dir.c_str());
  }
  GELOGI("Remove dir success, workspace dir is %s", ws_dir.c_str());
  return ge::GRAPH_SUCCESS;
}

Status Om2Utils::CompileGeneratedCppToSo(const std::vector<std::string> &cpp_file_paths,
                                         const std::string &so_output_path, const bool is_release) {
  GE_ASSERT_TRUE(!cpp_file_paths.empty(), "No cpp files provided");
  for (const auto &cpp_file_path : cpp_file_paths) {
    GE_ASSERT_TRUE(mmAccess2(cpp_file_path.c_str(), M_F_OK) == EN_OK, "Cpp file not exist: %s", cpp_file_path.c_str());
  }
  std::string ascend_install_path;
  GE_ASSERT_SUCCESS(Om2Utils::GetAscendHomePath(ascend_install_path), "Failed to get Ascend install path");

  std::string inc_path = ascend_install_path + "include";
  std::string pkg_inc_path = ascend_install_path + "pkg_inc";
  std::string lib_path = is_release ? (ascend_install_path + "lib64") : (ascend_install_path + "lib64/stub");
  std::string command =
      "g++ -std=c++17 -O2 -fPIC -shared "
      "-I " +
      inc_path + " -I " + pkg_inc_path + " -I " + pkg_inc_path + "/runtime" + " -I " + pkg_inc_path +
      "/runtime/runtime" + " -I " + pkg_inc_path + "/profiling" + " -L " + lib_path +
      " -Wl,--no-as-needed -lascendcl -lruntime -Wl,--as-needed"
      " -x c++ ";
  for (const auto &cpp_file_path : cpp_file_paths) {
    command += cpp_file_path + " ";
  }
  command += "-o " + so_output_path;
  GELOGI("[OM2] Compile generated cpp to so, command: %s", command.c_str());
  GE_ASSERT_TRUE(CheckPathInCmdIsValid(so_output_path, cpp_file_paths, inc_path, pkg_inc_path),
                 "CheckPathInCmdIsValid failed");
  GE_ASSERT_TRUE(system(command.c_str()) == 0, "Failed to compile so: %s", so_output_path.c_str());
  return GRAPH_SUCCESS;
}

}  // namespace ge
