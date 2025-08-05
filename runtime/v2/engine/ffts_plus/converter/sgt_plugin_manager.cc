/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "sgt_plugin_manager.h"
#include "framework/common/debug/log.h"
#include "engine/aicore/fe_rt2_common.h"
namespace gert {
namespace {
  const std::string kGraphTuneExecutorLib = "libgraphtuner_executor.so";
}

SgtPluginManager &SgtPluginManager::GetInstance() {
  static SgtPluginManager sgt_plugin_manager;
  return sgt_plugin_manager;
}

ge::Status SgtPluginManager::GetSgtFunctions() {
  std::map<std::string, FFTSPreThreadFuncNew> g_funcs;
  GE_CHK_STATUS_RET(plugin_mgr_.GetAllFunctions("FFTSGraphPreThreadV2New", g_funcs), "Get PreThreadV2New failed.");
  std::map<std::string, FFTSThreadFunc> n_funcs;
  GE_CHK_STATUS_RET(plugin_mgr_.GetAllFunctions("FFTSNodeThreadV2", n_funcs), "Get ThreadV2 failed");

  if (g_funcs.empty() || n_funcs.empty()) {
    REPORT_FE_ERROR("Get Graph tune function failed, graph: %zu, node: %zu", g_funcs.size(), n_funcs.size());
    GELOGE(ge::INTERNAL_ERROR, "Get Graph tune function failed, graph:%zu, node:%zu", g_funcs.size(), n_funcs.size());
    return ge::INTERNAL_ERROR;
  }
  ffts_pre_thread_func_ = g_funcs.cbegin()->second;
  ffts_thread_func_ = n_funcs.cbegin()->second;
  GELOGD("Get SGT function successful.");
  return ge::SUCCESS;
}

ge::Status SgtPluginManager::Initialize() {
  const std::unique_lock<std::mutex> lock(mutex_);
  if (init_flag_) {
    GELOGI("SgtPluginManager already initialized.");
    return ge::SUCCESS;
  }
  std::string lib_path = ge::GetModelPath();
  (void)lib_path.append(kGraphTuneExecutorLib);
  GELOGI("Load graph tune plugin on lib: %s", lib_path.c_str());
  GE_CHK_STATUS_RET(plugin_mgr_.LoadSo(lib_path), "Load Graph tune executor failed[%s].", lib_path.c_str());

  GE_CHK_STATUS_RET(GetSgtFunctions(), "Get sgt functions failed.");
  init_flag_ = true;
  return ge::SUCCESS;
}

FFTSPreThreadFuncNew SgtPluginManager::GetPreThreadFunc() const {
  return ffts_pre_thread_func_;
}

FFTSThreadFunc SgtPluginManager::GetThreadFunc() const {
  return ffts_thread_func_;
}
}
