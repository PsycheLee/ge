/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "common/plugin_manager.h"
#include <fstream>
#include <iostream>
#include <memory>

namespace te {

/*
*  @ingroup te
*  @brief   release resources needed by TbeCompilerAdapter,
*  such as dlclose so files
*           and free tbe resources etc.
*  @return  SUCCESS or FAILED
*/
bool PluginManager::CloseHandle() {
  if(handle == nullptr)
  {
    return false;
  }
  if (dlclose(handle) != 0) {
    return false;
  }

  return true;
}

string PluginManager::RealPath(const string &path)
{
    if (path.empty()) {
        return "";
    }

    if (path.size() >= PATH_MAX) {
        return "";
    }

    char resovedPath[PATH_MAX] = {0};
    string res = "";

    if (realpath(path.c_str(), resovedPath) != nullptr) {
        res = resovedPath;
    }
    return res;
}

/*
*  @ingroup te
*  @brief   initial resources needed by TbeCompilerAdapter,
*  such as dlopen so files
*           and load function symbols etc.
*  @return  SUCCESS or FAILED
*/
bool PluginManager::OpenPlugin(const string& path) {
  std::string real_path = RealPath(path);
  if (real_path.empty()) {
    return false;
  }

  // return when dlopen is failed
  handle = mmDlopen(real_path.c_str(), RTLD_NOW | RTLD_GLOBAL);
  if(handle == nullptr)
  {
    return false;
  }
  return true;
}

/*
*  @ingroup te
*  @brief   return tbe so name
*  @return  tbe so name
*/
const string PluginManager::GetSoName() const { return so_name; }

}  // namespace te
