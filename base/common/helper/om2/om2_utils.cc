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
#include "graph/utils/file_utils.h"
#include "graph/utils/op_type_utils.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/ge_context.h"
#include "common/opskernel/ops_kernel_info_types.h"


namespace ge {
namespace {
const std::regex kSafePathRegex(R"(^(?!.*\.{2})[A-Za-z0-9./+\-_]+$)");  // 允许字母、数字、_ / . -, 但禁止..
const std::regex kOpNameInvalidRegex("[./]");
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


}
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

Status Om2Utils::GetOm2WorkspaceDir(std::string &ws_dir, const std::string &sub_dir) {
  GE_ASSERT_SUCCESS(GetWorkspaceBaseDir(ws_dir));
  ws_dir += sub_dir.empty() ? ".ascend_temp/.tmp_om2_workspace/" : (".ascend_temp/.tmp_om2_workspace/" + sub_dir + "/");
  GELOGD("workspace dir is %s", ws_dir.c_str());
  return ge::GRAPH_SUCCESS;
}

Status Om2Utils::CreateOm2WorkspaceDir(std::string &ws_dir, const std::string &sub_dir) {
  GE_ASSERT_SUCCESS(GetOm2WorkspaceDir(ws_dir, sub_dir));
  GE_ASSERT_TRUE(mmAccess2(ws_dir.c_str(), M_F_OK) != EN_OK);
  GE_ASSERT_TRUE(ge::CreateDir(ws_dir) == 0);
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

std::string Om2Utils::GetKernelNameWithExtension(const std::string &kernel_name) {
  const auto pos = kernel_name.find("__kernel");
  if (pos != std::string::npos) {
    return kernel_name.substr(0, pos) + ".o";
  }
  return kernel_name + ".o";
}

std::string Om2Utils::GetOpName(const OpDescPtr &op_desc) {
  std::string origin_op_name = op_desc->GetName();
  return std::regex_replace(origin_op_name, kOpNameInvalidRegex, "_");
}

ge::Status Om2Utils::GetMagic(const OpDescPtr &op_desc, std::string &magic) {
  std::string json_string;
  GE_IF_BOOL_EXEC(AttrUtils::GetStr(op_desc, TVM_ATTR_NAME_MAGIC, json_string),
                  GELOGI("Get json_string of tvm_magic from op_desc."));
  static const std::unordered_map<std::string, std::string> rt_to_acl_magic = {
      {"RT_DEV_BINARY_MAGIC_ELF",  "ACL_RT_BINARY_MAGIC_ELF_AICORE"},
      {"RT_DEV_BINARY_MAGIC_ELF_AIVEC", "ACL_RT_BINARY_MAGIC_ELF_VECTOR_CORE"},
      {"RT_DEV_BINARY_MAGIC_ELF_AICUBE", "ACL_RT_BINARY_MAGIC_ELF_CUBE_CORE"},
  };
  if (json_string == "RT_DEV_BINARY_MAGIC_ELF_AICPU" || json_string == "RT_DEV_BINARY_MAGIC_ELF" ||
      json_string == "RT_DEV_BINARY_MAGIC_ELF_AIVEC" || json_string == "RT_DEV_BINARY_MAGIC_ELF_AICUBE") {
    magic =
        (rt_to_acl_magic.find(json_string) == rt_to_acl_magic.end()) ? json_string : rt_to_acl_magic.at(json_string);
  } else {
    GELOGE(PARAM_INVALID, "[Check][JsonStr]Attr:%s in op:%s(%s), value:%s check invalid", TVM_ATTR_NAME_MAGIC.c_str(),
           op_desc->GetName().c_str(), op_desc->GetType().c_str(), json_string.c_str());
    REPORT_INNER_ERR_MSG("E19999", "Attr:%s in op:%s(%s), value:%s check invalid", TVM_ATTR_NAME_MAGIC.c_str(),
                         op_desc->GetName().c_str(), op_desc->GetType().c_str(), json_string.c_str());
    return PARAM_INVALID;
  }

  return SUCCESS;
}

bool Om2Utils::IsSupportedTask(ModelTaskType model_task_type) {
  return model_task_type == ModelTaskType::MODEL_TASK_KERNEL ||
         model_task_type == ModelTaskType::MODEL_TASK_ALL_KERNEL ||
         model_task_type == ModelTaskType::MODEL_TASK_VECTOR_KERNEL ||
         model_task_type == ModelTaskType::MODEL_TASK_VECTOR_ALL_KERNEL ||
         model_task_type == ModelTaskType::MODEL_TASK_PREPROCESS_KERNEL ||
         model_task_type == ModelTaskType::MODEL_TASK_END_GRAPH;
}

bool Om2Utils::IsAllKernel(const ModelTaskType task_type) {
  return (task_type == ModelTaskType::MODEL_TASK_ALL_KERNEL) ||
         (task_type == ModelTaskType::MODEL_TASK_VECTOR_ALL_KERNEL);
}

bool Om2Utils::IsAICoreKernel(const ge::ccKernelType kernel_type) {
  static std::set<ge::ccKernelType> aicore_kernel_type{ge::ccKernelType::TE, ge::ccKernelType::MIX_AICORE,
                                                       ge::ccKernelType::MIX_VECTOR_CORE};
  return aicore_kernel_type.count(kernel_type) > 0UL;
}

Status Om2Utils::CompileGeneratedCppToSo(const std::vector<std::string> &cpp_file_paths,
                                         const std::string &so_output_path,
                                         bool is_release) {
  GE_ASSERT_TRUE(!cpp_file_paths.empty(), "No cpp files provided");
  for (const auto &cpp_file_path : cpp_file_paths) {
    GE_ASSERT_TRUE(mmAccess2(cpp_file_path.c_str(), M_F_OK) == EN_OK,
                   "Cpp file not exist: %s", cpp_file_path.c_str());
  }
  std::string ascend_install_path;
  GE_ASSERT_SUCCESS(Om2Utils::GetAscendHomePath(ascend_install_path), "Failed to get Ascend install path");

  std::string inc_path = ascend_install_path + "include";
  std::string pkg_inc_path = ascend_install_path + "pkg_inc";
  std::string lib_path = is_release
                             ? (ascend_install_path + "lib64")
                             : (ascend_install_path + "lib64/stub");
  std::string command =
      "g++ -std=c++17 -O2 -fPIC -shared "
      "-I " + inc_path +
      " -I " + pkg_inc_path +
      " -I " + pkg_inc_path + "/runtime" +
      " -I " + pkg_inc_path + "/runtime/runtime" +
      " -I " + pkg_inc_path + "/profiling" +
      " -L " + lib_path +
      " -Wl,--no-as-needed -lascendcl -lruntime -Wl,--as-needed"
      " -x c++ ";
  for (const auto &cpp_file_path : cpp_file_paths) {
    command += cpp_file_path + " ";
  }
  command += "-o " + so_output_path;
  GELOGI("[OM2] Compile generated cpp to so, command: %s", command.c_str());
  GE_ASSERT_TRUE(CheckPathInCmdIsValid(so_output_path, cpp_file_paths, inc_path, pkg_inc_path),
                 "CheckPathInCmdIsValid failed");
  GE_ASSERT_TRUE(system(command.c_str()) == 0,
                 "Failed to compile so: %s", so_output_path.c_str());
  return GRAPH_SUCCESS;
}

} // namespace ge
