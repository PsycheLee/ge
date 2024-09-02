/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_RUNTIME_HETEROGENEOUS_COMMON_UTILS_OS_UTILS_H_
#define AIR_RUNTIME_HETEROGENEOUS_COMMON_UTILS_OS_UTILS_H_

#include <sys/types.h>
#include "mmpa/mmpa_api.h"
#include "external/ge/ge_api_error_codes.h"

namespace ge {
class ProcessUtils {
 public:
  ProcessUtils() = delete;
  ~ProcessUtils() = delete;

  static pid_t Fork();
  static int32_t Execute(const std::string &path, char_t *const argv[]);
  static Status System(const std::string &cmd, bool print_err = true);
  static Status SystemByExecuteUser(const std::string &cmd);
  static Status AddToCgroup();
  static Status AddToCgroup(int32_t device_id);
  static Status AddToCtrlCpu();
  static Status GetIpaddr(const std::string &name, std::string &ipaddr);
  static pid_t WaitPid(pid_t pid, int32_t *wstatus, int options);
  static Status CreateDir(const std::string &directory_path);
  static Status CreateDir(const std::string &directory_path, uint32_t mode);
  static Status IsValidPath(const std::string &path);
  static Status SwapUserForExecute(const std::string &swap_user_name);
  static Status SwapProcessUser(const std::string &swap_user_name);
  static std::string NormalizePath(const std::string &path);

 private:
  static Status SwapEuidAndEgid(uid_t swap_euid, gid_t swap_egid);
  static Status SwapUidAndGid(uid_t swap_uid, gid_t swap_gid);
  static Status GetUserUid(const std::string &user_name, uid_t &uid, gid_t &gid);
  static Status SwapGroupList(const std::string &swap_user_name, gid_t gid);
  static Status DoMkdir(const char_t *tmp_dir_path, mmMode_t mode);
};
}  // namespace ge

#endif  // AIR_RUNTIME_HETEROGENEOUS_COMMON_UTILS_OS_UTILS_H_
