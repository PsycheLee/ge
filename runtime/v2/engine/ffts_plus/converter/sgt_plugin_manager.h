/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#ifndef AIR_CXX_RUNTIME_V2_ENGINE_FFTS_PLUS_SGT_PLUGIN_MANAGER_H_
#define AIR_CXX_RUNTIME_V2_ENGINE_FFTS_PLUS_SGT_PLUGIN_MANAGER_H_

#include "common/plugin/plugin_manager.h"
#include "exe_graph/lowering/value_holder.h"
#include "register/ffts_node_converter_registry.h"
namespace gert {
class SgtPluginManager {
 public:
  static SgtPluginManager &GetInstance();
  ge::Status Initialize();
  FFTSPreThreadFuncNew GetPreThreadFunc() const;
  FFTSThreadFunc GetThreadFunc() const;
 private:
  SgtPluginManager() = default;
  ~SgtPluginManager() = default;
  ge::Status GetSgtFunctions();

  std::mutex mutex_;
  ge::PluginManager plugin_mgr_;
  bool init_flag_{false};
  FFTSPreThreadFuncNew ffts_pre_thread_func_;
  FFTSThreadFunc ffts_thread_func_;
};
}  // namespace gert

#endif  // AIR_CXX_RUNTIME_V2_ENGINE_FFTS_PLUS_SGT_PLUGIN_MANAGER_H_
