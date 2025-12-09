/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
* This file is a part of the CANN Open Software.
* Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
* Please refer to the License for details. You may not use this file except in compliance with the License.
* THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
* INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
* See LICENSE in the root of the software repository for the full text of the License.
* ===================================================================================================================*/

#include "om2_utils.h"
#include "mmpa/mmpa_api.h"
#include "common/ge_common/debug/ge_log.h"
#include "common/checker.h"
#include "graph/utils/file_utils.h"
namespace ge {
namespace {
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
  ws_dir += ".ascend_temp/.tmp_om2_workspace/" + sub_dir + "/";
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
} // namespace ge
