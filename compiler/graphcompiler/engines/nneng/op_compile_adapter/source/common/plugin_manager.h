/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef ATC_OPCOMPILER_TE_FUSION_SOURCE_COMMON_PLUGIN_MANAGER_H_
#define ATC_OPCOMPILER_TE_FUSION_SOURCE_COMMON_PLUGIN_MANAGER_H_

#include <functional>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <memory>
#include "mmpa/mmpa_api.h"

namespace te {
using std::vector;
using std::string;
using std::function;

class PluginManager {
 public:
  explicit PluginManager(const string &name) : so_name(name) {}

  ~PluginManager() {}

  /*
  *  @ingroup te
  *  @brief   return tbe so name
  *  @return  tbe so name
  */
  const string GetSoName() const;

  /*
  *  @ingroup te
  *  @brief   initial resources needed by TbeCompilerAdapter,
  *  such as dlopen so files and load function symbols etc.
  *  @return  SUCCESS or FAILED
  */
  bool OpenPlugin(const string& path);

  /*
*  @ingroup te
*  @brief   release resources needed by TbeCompilerAdapter,
*  such as dlclose so files and free tbe resources etc.
*  @return  SUCCESS or FAILED
*/
  bool CloseHandle();

  string RealPath(const string &path);

  /*
  *  @ingroup te
  *  @brief   load function symbols from so files
  *  @return  SUCCESS or FAILED
  */
  template <typename R, typename... Types>
  bool GetFunction(const string& func_name, function<R(Types... args)>& func) const {
    func = (R(*)(Types...))mmDlsym(handle, func_name.c_str());
    if(func == nullptr)
    {
      return false;
    }
    return true;
  }

  template <typename R, typename... Types>
  bool GetFunctionFromTbePlugin(const string& func_name, function<R(Types... args)>& func) {
    bool ret = GetFunction(func_name, func);
    if (ret != true) {
      // No matter we close it successfully or not, we will return FAILED because we failed to get fucntion.
      (void)CloseHandle();
      return false;
    }
    return true;
  }

 private:
  string so_name;
  void* handle{nullptr};
};
using PluginManagerPtr = std::shared_ptr<te::PluginManager>;
}  // namespace te
#endif  // ATC_OPCOMPILER_TE_FUSION_SOURCE_COMMON_PLUGIN_MANAGER_H_
