/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "compiled_model_cache_util.h"
#include "common/util/error_manager/error_manager.h"

namespace ge {
bool CompiledModelCacheUtil::CheckFileExist(const std::string &file_path) {
  return mmAccess(file_path.c_str()) == EN_OK;
}

Status CompiledModelCacheUtil::GenDirectory(const std::string &dir_path) {
  GE_CHK_BOOL_EXEC(!dir_path.empty(), return -1, "directory path is empty.");
  auto dir_path_len = dir_path.length();
  if (dir_path_len >= PATH_MAX) {
    ErrorManager::GetInstance().ATCReportErrMessage(
        "E19002", {"filepath", "size"}, {dir_path, std::to_string(PATH_MAX)});
    GELOGW("Path[%s] len is too long, it must be less than %d", dir_path.c_str(), PATH_MAX);
    return -1;
  }
  char tmp_dir_path[PATH_MAX] = {0};
  for (size_t i = 0; i < dir_path_len; i++) {
    tmp_dir_path[i] = dir_path[i];
    if ((tmp_dir_path[i] == '\\') || (tmp_dir_path[i] == '/')) {
      if (access(tmp_dir_path, F_OK) != 0) {
        int32_t ret = mmMkdir(tmp_dir_path, S_IRUSR | S_IWUSR | S_IXUSR);  // 700
        if (ret != 0) {
          if (errno != EEXIST) {
            char_t err_buf[kMaxErrStrLen + 1U] = {};
            const auto err_msg = mmGetErrorFormatMessage(mmGetErrorCode(), &err_buf[0], kMaxErrStrLen);
            REPORT_CALL_ERROR("E19999",
                              "Can not create directory %s. Make sure the directory exists and writable. errmsg:%s",
                              dir_path.c_str(), err_msg);
            GELOGW("Can not create directory %s. Make sure the directory exists and writable. errmsg:%s",
                   dir_path.c_str(), err_msg);
            return ret;
          }
        }
      }
    }
  }
  int32_t ret = mmMkdir(dir_path.c_str(), S_IRUSR | S_IWUSR | S_IXUSR);  // 700
  if (ret != 0) {
    if (errno != EEXIST) {
      char_t err_buf[kMaxErrStrLen + 1U] = {};
      const auto err_msg = mmGetErrorFormatMessage(mmGetErrorCode(), &err_buf[0], kMaxErrStrLen);
      REPORT_CALL_ERROR("E19999",
                        "Can not create directory %s. Make sure the directory exists and writable. errmsg:%s",
                        dir_path.c_str(), err_msg);
      GELOGW("Can not create directory %s. Make sure the directory exists and writable. errmsg:%s",
             dir_path.c_str(), err_msg);
      return ret;
    }
  }
  return SUCCESS;
}

Status CompiledModelCacheUtil::ReadJsonFile(const std::string &file_path, nlohmann::json &json_obj) {
  std::ifstream file_stream(file_path);
  GE_CHK_BOOL_RET_STATUS(file_stream.is_open(), FAILED, "Failed to open json file[%s]", file_path.c_str());
  try {
    file_stream >> json_obj; // file read
  } catch (const nlohmann::json::exception &e) {
    GELOGE(FAILED, "Failed to read json file[%s], err msg: %s", file_path.c_str(), e.what());
    return FAILED;
  }
  // check whether write file error.
  GE_CHK_BOOL_RET_STATUS(file_stream.good(), FAILED, "Failed to read json file[%s], error msg = %s", file_path.c_str(),
                         strerror(errno));
  GELOGD("Read json file[%s] success, content is:%s", file_path.c_str(), json_obj.dump().c_str());
  return SUCCESS;
}

Status CompiledModelCacheUtil::WriteJsonFile(const std::string &file_path, const nlohmann::json &json_obj) {
  std::ofstream out_stream(file_path);
  GE_CHK_BOOL_RET_STATUS(out_stream.is_open(), FAILED, "Failed to open json file:%s", file_path.c_str());
  try {
    out_stream << json_obj;
  } catch (const std::exception &e) {
    GELOGE(FAILED, "Failed to write json file:%s, err msg: %s", file_path.c_str(), e.what());
    return FAILED;
  }
  GE_CHK_BOOL_RET_STATUS(out_stream.good(), FAILED, "Failed to write json file[%s], error msg = %s", file_path.c_str(),
                         strerror(errno));
  return SUCCESS;
}
} // namespace ge