/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "data_flow_utils.h"
#include "mmpa/mmpa_api.h"
#include "framework/common/debug/ge_log.h"

namespace ge {
std::string DataFlowUtils::GetAscendHomePath() {
  const char *env_value = nullptr;
  constexpr const char *kAscendHomePath = "ASCEND_HOME_PATH";
  MM_SYS_GET_ENV(MM_ENV_ASCEND_HOME_PATH, env_value);
  if (env_value != nullptr) {
    std::string file_path(env_value);
    GEEVENT("env:%s value=%s.", kAscendHomePath, file_path.c_str());
    return file_path;
  }
  constexpr const char *kDefaultLatestInstallPath = "/usr/local/Ascend/latest";
  GEEVENT("env:%s do not exist, use default path:%s", kAscendHomePath, kDefaultLatestInstallPath);
  return kDefaultLatestInstallPath;
}
}  // namespace ge
