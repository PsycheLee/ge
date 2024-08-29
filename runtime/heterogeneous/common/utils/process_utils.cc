/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "common/utils/process_utils.h"
#include <unistd.h>
#include <fstream>
#include <cstdlib>
#include <csignal>
#include <regex>
#include <pwd.h>
#include <grp.h>
#include <arpa/inet.h>
#include <net/if.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include "common/checker.h"
#include "common/debug/ge_log.h"
#include "common/debug/log.h"
#include "common/utils/deploy_location.h"

namespace ge {
namespace {
constexpr char_t kValidChars[] = "[A-Za-z\\d/_.-]+";
constexpr char_t kInvalidChars[] = "[^A-Za-z\\d/_.-]+";
}
pid_t ProcessUtils::Fork() {
  return fork();
}

int32_t ProcessUtils::Execute(const std::string &path, char_t *const *argv) {
  return execv(path.c_str(), argv);
}

Status ProcessUtils::SystemByExecuteUser(const std::string &cmd) {
  // npu may swap user.
  if (DeployLocation::IsNpu() && (getuid() != geteuid())) {
    std::string limit_cmd = "su HwHiAiUser -c \"" + cmd + "\"";
    return ProcessUtils::System(limit_cmd);
  }
  return ProcessUtils::System(cmd);
}

Status ProcessUtils::System(const std::string &cmd, bool print_err) {
  sighandler_t old_handler = signal(SIGCHLD, SIG_DFL);
  GE_MAKE_GUARD(old_handler, [&old_handler]() { signal(SIGCHLD, old_handler); });
  auto status = system(cmd.c_str());
  if (status == -1) {
    if (print_err) {
      GELOGE(FAILED, "Failed to execute cmd.");
    }
    return FAILED;
  }

  if (WIFEXITED(status) && (WEXITSTATUS(status) == 0)) {
    return SUCCESS;
  }

  if (print_err) {
    GELOGE(FAILED, "Execute cmd result failed, ret = %d.", WEXITSTATUS(status));
  }
  return FAILED;
}

Status ProcessUtils::AddToCgroup() {
  std::string cmd = "cd /var/ && sudo ./tsdaemon_add_to_usermemory.sh " + std::to_string(getpid());
  GE_CHK_STATUS_RET(ProcessUtils::System(cmd), "Execute cmd[%s] to add cgroup failed.", cmd.c_str());
  return SUCCESS;
}

Status ProcessUtils::AddToCgroup(int32_t device_id) {
  const std::string vf_id = "0";
  std::string cmd = "cd /var/ && sudo ./tsdaemon_add_to_usermemory.sh " + std::to_string(getpid()) + " " +
                    std::to_string(device_id) + " " + vf_id + " helper";
  GE_CHK_STATUS_RET(ProcessUtils::System(cmd), "Execute cmd[%s] to add cgroup failed.", cmd.c_str());
  return SUCCESS;
}

Status ProcessUtils::AddToCtrlCpu() {
  const std::string shell_path = "/var/add_process_to_ctrlcpu.sh";
  const std::string real_path = RealPath(shell_path.c_str());
  if (real_path.empty()) {
    GELOGW("Shell[%s] to add ctrlcpu is not exist.", shell_path.c_str());
    return SUCCESS;
  }
  std::string cmd = "cd /var/ && sudo ./add_process_to_ctrlcpu.sh " + std::to_string(getpid());
  GE_CHK_STATUS_RET(ProcessUtils::System(cmd), "Execute cmd[%s] to add ctrlcpu failed.", cmd.c_str());
  return SUCCESS;
}

Status ProcessUtils::GetIpaddr(const std::string &name, std::string &ipaddr) {
  auto socket_fd = mmSocket(AF_INET, SOCK_DGRAM, 0);
  if (socket_fd == EN_ERROR) {
    GELOGE(FAILED, "[Get][Fd] Get socket fd error.");
    return FAILED;
  }

  const size_t kBufsize = 1024U;
  char_t buf[kBufsize]{};
  struct ifconf ifc;
  ifc.ifc_len = kBufsize;
  ifc.ifc_buf = buf;
  mmIoctlBuf ioctl_buf;
  ioctl_buf.inbuf = &ifc;
  auto ret = mmIoctl(socket_fd, SIOCGIFCONF, &ioctl_buf);
  if (ret != EN_OK) {
    GELOGE(FAILED, "[Get][Ifconfig] Get ifconfig info error.");
    return FAILED;
  }

  struct ifreq *ifr = reinterpret_cast<struct ifreq *>(buf);
  for (size_t i = 0U; i < ifc.ifc_len / sizeof(struct ifreq); ++i) {
    struct sockaddr_in *addr = reinterpret_cast<struct sockaddr_in *>(&(ifr->ifr_addr));
    char_t ip[INET_ADDRSTRLEN]{};
    auto addr_ret = inet_ntop(AF_INET, &(addr->sin_addr), ip, INET_ADDRSTRLEN);
    GE_CHECK_NOTNULL(addr_ret);
    std::string r_name = ifr->ifr_name;
    if  (r_name != name) {
      ifr += 1;
      continue;
    }
    ipaddr = ip;
    GELOGI("[Get][Ip] Get ipaddr success, ifr name = %s, ip = %s.", ifr->ifr_name, ip);
    return SUCCESS;
  }
  GELOGE(FAILED, "[Get][Ip] Get ipaddr failed, net name = %s", name.c_str());
  return FAILED;
}

pid_t ProcessUtils::WaitPid(pid_t pid, int32_t *wstatus, int options) {
  return waitpid(pid, wstatus, options);
}

Status ProcessUtils::DoMkdir(const char_t *tmp_dir_path, mmMode_t mode) {
  if (mmAccess2(tmp_dir_path, M_F_OK) != EN_OK) {
    const int32_t ret = mmMkdir(tmp_dir_path, mode);
    if (ret != 0) {
      auto create_errno = errno;
      // may create dir multi thread
      if (mmAccess2(tmp_dir_path, M_F_OK) != EN_OK) {
        REPORT_CALL_ERROR("E18888",
                          "Can not create directory %s. Make sure the directory "
                          "exists and writable. errmsg:%s",
                          tmp_dir_path, GetErrorNumStr(create_errno).c_str());
        GELOGE(FAILED, "Create directory %s failed, reason:%s. Make sure the "
                      "directory exists and writable.",
              tmp_dir_path, GetErrorNumStr(create_errno).c_str());
        return FAILED;
      }
    }
  }
  return SUCCESS;
}

Status ProcessUtils::CreateDir(const std::string &directory_path) {
  constexpr auto mode = static_cast<uint32_t>(M_IRUSR | M_IWUSR | M_IXUSR);
  return ProcessUtils::CreateDir(directory_path, mode);
}

Status ProcessUtils::CreateDir(const std::string &directory_path, uint32_t mode) {
  if (directory_path.empty()) {
    REPORT_INNER_ERROR("E18888", "directory path is empty, check invalid");
    GELOGE(FAILED, "[Check][Param] directory path is empty.");
    return FAILED;
  }

  const auto dir_path_len = directory_path.length();
  if (dir_path_len >= static_cast<size_t>(MMPA_MAX_PATH)) {
    ErrorManager::GetInstance().ATCReportErrMessage("E19002", {"filepath", "size"},
                                                    {directory_path, std::to_string(MMPA_MAX_PATH)});
    GELOGE(FAILED, "Path %s len is too long, it must be less than %d", directory_path.c_str(), MMPA_MAX_PATH);
    return FAILED;
  }
  char_t tmp_dir_path[MMPA_MAX_PATH] = {};
  const auto mkdir_mode = static_cast<mmMode_t>(mode);
  for (size_t i = 0U; i < dir_path_len; i++) {
    tmp_dir_path[i] = directory_path[i];
    if ((tmp_dir_path[i] == '\\') || (tmp_dir_path[i] == '/')) {
      GE_CHK_STATUS_RET(DoMkdir(&(tmp_dir_path[0U]), mkdir_mode), "Failed to mkdir");
    }
  }
  return DoMkdir(directory_path.c_str(), mkdir_mode);
}

Status ProcessUtils::IsValidPath(const std::string &path) {
  GE_CHK_BOOL_RET_STATUS((path.find("..") == std::string::npos),
                         FAILED,
                         "File path[%s] is invalid, include relative path.",
                         path.c_str());
  std::regex e(kValidChars);
  std::smatch sm;
  GE_CHK_BOOL_RET_STATUS(std::regex_match(path, sm, e), FAILED,
                         "Path[%s] is invalid, please use a-z, A-Z, 0-9, _, - and /",
                         path.c_str());
  return SUCCESS;
}

Status ProcessUtils::GetUserUid(const std::string &user_name, uid_t &uid, gid_t &gid) {
  if (user_name == "root") {
    // linux root uid is 0.
    uid = 0;
    gid = 0;
    return SUCCESS;
  }
  int64_t buf_size = sysconf(_SC_GETPW_R_SIZE_MAX);
  // get failed
  if (buf_size <= 0) {
    // enough buffer, 16384 is 0x4000, accord by man manual.
    buf_size = 16384;
  }
  std::vector<char> buf(static_cast<size_t>(buf_size));
  struct passwd pwd {};
  struct passwd *result = nullptr;
  int32_t ret = getpwnam_r(user_name.c_str(), &pwd, buf.data(), buf.size(), &result);
  if (result == nullptr) {
    // if user not found, ret ret is 0, and result is null.
    if (ret == 0) {
      GELOGE(FAILED, "user[%s] is not found, buf size=%zu.", user_name.c_str(), buf.size());
    } else {
      GELOGE(FAILED, "getpwnam_r failed, user name=%s, error=%d, error msg=%s.", user_name.c_str(), ret,
             GetErrorNumStr(ret).c_str());
    }
    return FAILED;
  }
  uid = result->pw_uid;
  gid = result->pw_gid;
  // when success, need clear buf mem, memset fix struct not need check result.
  (void)memset_s(&pwd, sizeof(pwd), '\0', sizeof(pwd));
  GE_ASSERT_EOK(memset_s(buf.data(), buf.size(), '\0', buf.size()), "memset buf failed, size=%zu.", buf.size());
  return SUCCESS;
}

Status ProcessUtils::SwapUserForExecute(const std::string &swap_user_name) {
  GELOGI("swap process executor to %s begin.", swap_user_name.c_str());
  uid_t swap_uid = 0;
  gid_t swap_gid = 0;
  const Status ret = GetUserUid(swap_user_name, swap_uid, swap_gid);
  if (ret != SUCCESS) {
    GELOGE(ret, "Swap process euid to user[%s] failed, as get user uid failed.", swap_user_name.c_str());
    return ret;
  }
  const uid_t euid = geteuid();
  if (swap_uid == euid) {
    GELOGI("Current execute user is same as swap user[%s], no need swap.", swap_user_name.c_str());
    return SUCCESS;
  }
  GE_CHK_STATUS_RET(SwapGroupList(swap_user_name, swap_gid), "swap user[%s] group list failed.",
                    swap_user_name.c_str());
  GE_CHK_STATUS_RET(ProcessUtils::SwapEuidAndEgid(swap_uid, swap_gid), "Set process euid to user[%s] failed.",
                    swap_user_name.c_str());
  GELOGI("swap process executor to %s success.", swap_user_name.c_str());
  return SUCCESS;
}

Status ProcessUtils::SwapProcessUser(const std::string &swap_user_name) {
  GELOGI("swap process user to %s begin.", swap_user_name.c_str());
  uid_t swap_uid = 0;
  gid_t swap_gid = 0;
  const Status ret = GetUserUid(swap_user_name, swap_uid, swap_gid);
  if (ret != SUCCESS) {
    GELOGE(ret, "Swap process uid to user[%s] failed, as get user uid failed.", swap_user_name.c_str());
    return ret;
  }
  const uid_t euid = geteuid();
  const uid_t uid = getuid();
  if (swap_uid == uid) {
    GELOGI("Current process user is same as swap user[%s], no need swap.", swap_user_name.c_str());
    return SUCCESS;
  }
  if (euid != uid) {
    // change back to real uid
    (void)ProcessUtils::SwapEuidAndEgid(uid, getgid());
  }
  GE_CHK_STATUS_RET(SwapGroupList(swap_user_name, swap_gid), "swap user[%s] group list failed.",
                    swap_user_name.c_str());
  GE_CHK_STATUS_RET(ProcessUtils::SwapUidAndGid(swap_uid, swap_gid), "Set process uid to user[%s] failed.",
                    swap_user_name.c_str());
  GELOGI("swap process user to %s success.", swap_user_name.c_str());
  return SUCCESS;
}

Status ProcessUtils::SwapEuidAndEgid(uid_t swap_euid, gid_t swap_egid) {
  const uid_t euid = geteuid();
  if (euid == swap_euid) {
    GELOGI("current euid is same as swap euid, no need swap, euid=%u.", euid);
    return SUCCESS;
  }
  errno = 0;
  int32_t set_ret = setegid(swap_egid);
  if (set_ret != 0) {
    const int32_t error_code = errno;
    GELOGE(FAILED, "setegid failed, egid=%u, ret=%d, error=%d, error msg=%s.", swap_egid, set_ret, error_code,
           GetErrorNumStr(error_code).c_str());
    return FAILED;
  }
  errno = 0;
  set_ret = seteuid(swap_euid);
  if (set_ret != 0) {
    const int32_t error_code = errno;
    GELOGE(FAILED, "seteuid failed, euid=%u, ret=%d, error=%d, error msg=%s.", swap_euid, set_ret, error_code,
           GetErrorNumStr(error_code).c_str());
    return FAILED;
  }
  return SUCCESS;
}

Status ProcessUtils::SwapUidAndGid(uid_t swap_uid, gid_t swap_gid) {
  uid_t uid = getuid();
  if (uid == swap_uid) {
    GELOGI("current uid is same as swap uid, no need swap, uid=%u.", uid);
    return SUCCESS;
  }
  errno = 0;
  int32_t set_ret = setgid(swap_gid);
  if (set_ret != 0) {
    const int32_t error_code = errno;
    GELOGE(FAILED, "setgid failed, gid=%u, ret=%d, error=%d, error msg=%s.", swap_gid, set_ret, error_code,
           GetErrorNumStr(error_code).c_str());
    return FAILED;
  }
  errno = 0;
  set_ret = setuid(swap_uid);
  if (set_ret != 0) {
    const int32_t error_code = errno;
    GELOGE(FAILED, "setuid failed, uid=%u, ret=%d, error=%d, error msg=%s.", swap_uid, set_ret, error_code,
           GetErrorNumStr(error_code).c_str());
    return FAILED;
  }
  return SUCCESS;
}

Status ProcessUtils::SwapGroupList(const std::string &swap_user_name, gid_t gid) {
  constexpr int32_t kMaxSupportGroupNum = 32;
  gid_t group_list[kMaxSupportGroupNum];
  int32_t group_num = kMaxSupportGroupNum;
  const int32_t get_ret = getgrouplist(swap_user_name.c_str(), gid, group_list, &group_num);
  if (get_ret < 0) {
    GELOGE(FAILED, "getgrouplist failed, user=%s, gid=%u, ret=%d, group buf size=%d, out group_num=%d.",
           swap_user_name.c_str(), gid, get_ret, kMaxSupportGroupNum, group_num);
    return FAILED;
  }
  GELOGI("user[%s] group list num is %d.", swap_user_name.c_str(), group_num);
  const int32_t set_ret = setgroups(static_cast<size_t>(group_num), group_list);
  if (set_ret != 0) {
    const int32_t error_code = errno;
    GELOGE(FAILED, "setgroups failed, user=%s, gid=%u, ret=%d, group_num=%d, error=%d, error msg=%s.",
           swap_user_name.c_str(), gid, set_ret, group_num, error_code, GetErrorNumStr(error_code).c_str());
    return FAILED;
  }
  return SUCCESS;
}

std::string ProcessUtils::NormalizePath(const string &path) {
  std::regex e(kInvalidChars);
  return std::regex_replace(path, e, "_");
}
}  // namespace ge
