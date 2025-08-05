/* Copyright (c) 2024 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "engine_manager.h"

#include <string>
#include "inc/ffts_log.h"
#include "inc/ffts_utils.h"
#include "inc/ffts_configuration.h"
#include "common/sgt_slice_type.h"
#include "inc/ffts_type.h"
#include "ge/ge_api_types.h"

using std::map;
using std::string;

namespace ffts {
EngineManager::EngineManager() : ffts_plus_graph_opt_(nullptr), inited_(false) {}

EngineManager::~EngineManager() {}

EngineManager &EngineManager::Instance(const std::string &engine_name) {
  FFTS_LOGD("Instance get, engine_name:[%s]", engine_name.c_str());
  static EngineManager ffts_plus_em;
  return ffts_plus_em;
}

Status EngineManager::Initialize(const map<string, string> &options, const std::string &engine_name,
                                 std::string &soc_version) {
  FFTS_LOGD("Initialize start, engine_name:[%s]", engine_name.c_str());
  FFTS_TIMECOST_START(EngineMgrInit);
  if (inited_) {
    FFTS_LOGW("EngineManager has been initialized; returning directly!");
    return SUCCESS;
  }
  soc_version_ = soc_version;
  FFTS_MAKE_SHARED(
          ffts_plus_graph_opt_ = std::make_shared<FFTSPlusGraphOptimizer>(),
          return FAILED);
  FFTS_CHECK_NOTNULL(ffts_plus_graph_opt_);
  Status ret = ffts_plus_graph_opt_->Initialize(options, nullptr);
  if (ret != SUCCESS) {
    REPORT_FFTS_ERROR("[EngineMngr][Init] FFTSPlusGraphOptimizer init failed.");
    return GRAPH_OPTIMIZER_INIT_FAILED;
  }
  Configuration &config = Configuration::Instance();
  ret = config.Initialize();
  if (ret != SUCCESS) {
    FFTS_LOGW("[EngineMngr][Init] Configuration init failed");
  }
  inited_ = true;
  FFTS_LOGI("Initialize successfully.");
  FFTS_TIMECOST_END(EngineMgrInit, "EngineManager::Initialize");
  return SUCCESS;
}

Status EngineManager::Finalize() {
  if (inited_) {
    FFTS_TIMECOST_START(EngineMgrFinal);
    FFTS_LOGD("Finalize begin.");

    Status ret = SUCCESS;
    if (ffts_plus_graph_opt_ != nullptr) {
      ret = ffts_plus_graph_opt_->Finalize();
      FFTS_LOGE_IF(ret != SUCCESS, "Finalize GraphOptimizer failed!");
    }
    if (ret != SUCCESS) {
      FFTS_LOGW("EngineManager finalize not successfully!");
      return FAILED;
    }
    Configuration &config = Configuration::Instance();
    ret = config.Finalize();
    if (ret != SUCCESS) {
      FFTS_LOGW("[EngineMngr][Init] Configuration finalize failed");
    }
    inited_ = false;
    FFTS_LOGD("Finalize successfully.");
    FFTS_TIMECOST_END(EngineMgrFinal, "EngineManager::Finalize");
    return SUCCESS;
  }

  FFTS_LOGW("Already Finalized, directly return.");
  return SUCCESS;
}


/*
 * to get the information of Graph Optimizer
 * param[out] the map of Graph Optimizer
 */
void EngineManager::GetGraphOptimizerObjs(map<string, GraphOptimizerPtr> &graph_optimizers,
                                          const std::string &engine_name) {
  FFTS_LOGD("Get GraphOptimizer start.");
  if (ffts_plus_graph_opt_ == nullptr) {
    FFTS_LOGD("Engine named %s is not initialized.", engine_name.c_str());
    return;
  }
  graph_optimizers[kFFTSPlusCoreName] = ffts_plus_graph_opt_;
  FFTS_LOGD("Get GraphOptimizer success.");
}

std::string EngineManager::GetSocVersion() {
  return soc_version_;
}
}  // namespace ffts
