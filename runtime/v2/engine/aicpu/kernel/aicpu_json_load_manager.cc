/* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * ===================================================================================================================*/

#include "aicpu_json_load_manager.h"
#include "common/checker.h"
#include "graph/ge_error_codes.h"
#include "common/plugin/ge_make_unique_util.h"
#include "framework/common/debug/log.h"
#include "runtime/dev.h"

 
using namespace ge;
namespace {
  constexpr size_t kSocVersionLen = 128U;
}
namespace gert {
  bool JsonLoadManger::has_aicpu_load_ = false;
  rtBinHandle JsonLoadManger::aicpu_bin_handle_ = nullptr;
  bool JsonLoadManger::has_tf_load_ = false;
  rtBinHandle JsonLoadManger::tf_bin_handle_ = nullptr;
  std::mutex JsonLoadManger::aicpu_bin_mutex_{};
  std::mutex JsonLoadManger::tf_bin_mutex_{};
  bool JsonLoadManger::is_supported_newlaunch_ = true;
  std::string JsonLoadManger::soc_version_ = "";
  std::mutex JsonLoadManger::soc_vesion_mutex_{};

  JsonLoadManger::~JsonLoadManger() {
    has_aicpu_load_ = false;
    aicpu_bin_handle_ = nullptr;
    has_tf_load_ = false;
    tf_bin_handle_ = nullptr;
    is_supported_newlaunch_ = true;
    soc_version_ = "";
  }
  
  ge::graphStatus JsonLoadManger::loadBinaryFromJson(std::string ops_json_path, rtBinHandle &bin_handle) {
    rtLoadBinaryConfig_t optional_cfg = {nullptr, 1U};
    auto load_bin_optionas = ge::MakeUnique<rtLoadBinaryOption_t>();
    GE_ASSERT_NOTNULL(load_bin_optionas);
    optional_cfg.options = load_bin_optionas.get();

    optional_cfg.options->optionId = RT_LOAD_BINARY_OPT_CPU_KERNEL_MODE;
    optional_cfg.options->value.cpuKernelMode = 0;
    GE_ASSERT_SUCCESS(rtsBinaryLoadFromFile(ops_json_path.c_str(), &optional_cfg, &bin_handle));
    GE_ASSERT_NOTNULL(bin_handle);
    return ge::GRAPH_SUCCESS;
  }

  ge::graphStatus JsonLoadManger::LoadAicpuBinaryFromJson(std::string json_path) {
    std::unique_lock<std::mutex> lk(aicpu_bin_mutex_);
    if (has_aicpu_load_) {
      GELOGI("Load aicpu binary from json success, not need to load again.");
      return ge::GRAPH_SUCCESS;
    } 
    if (loadBinaryFromJson(json_path, aicpu_bin_handle_) != ge::GRAPH_SUCCESS) {
      GELOGE(ge::FAILED, "Load aicpu binary from json %s failed.", json_path.c_str());
      return ge::FAILED; 
    }
    has_aicpu_load_ = true;
    GELOGI("Load aicpu binary from json %s successfully.", json_path.c_str());
    return ge::GRAPH_SUCCESS;
  }

  ge::graphStatus JsonLoadManger::LoadTfBinaryFromJson(std::string json_path) {
    std::unique_lock<std::mutex> lk(tf_bin_mutex_);
    if (has_tf_load_) {
      GELOGI("Load tf binary from json success, not need load again.");
      return ge::GRAPH_SUCCESS;
    } 
    if (loadBinaryFromJson(json_path, tf_bin_handle_) != ge::GRAPH_SUCCESS) {
      GELOGE(ge::FAILED, "Load tf binary from json %s failed.", json_path.c_str());
      return ge::FAILED; 
    }
    has_tf_load_ = true;
    GELOGI("Load tf binary from json %s successfully.", json_path.c_str());
    return ge::GRAPH_SUCCESS;
  }

  ge::graphStatus JsonLoadManger::SetSuportedNewLaunchFlag() {
    std::unique_lock<std::mutex> lk(soc_vesion_mutex_);
    if (soc_version_ != "") {
      GELOGI("Get soc version %s successfully, no need to reload.", soc_version_.c_str());
      return ge::GRAPH_SUCCESS;
    }
    char soc_version[kSocVersionLen] = {0};
    if (rtGetSocVersion(soc_version, kSocVersionLen) != ge::GRAPH_SUCCESS) {
      GELOGE(ge::FAILED, "Get soc version %s failed.", soc_version_.c_str());
      return ge::FAILED; 
    }
    if ((strncmp(soc_version, "Ascend910_95", (sizeof("Ascend910_95") - 1UL)) == 0)
       || (strncmp(soc_version, "Ascend910_96", (sizeof("Ascend910_96") - 1UL)) == 0)) {
        is_supported_newlaunch_ = false;
    }
    soc_version_ = std::string(soc_version);
    GELOGI("Get soc version %s successfully.", soc_version_.c_str());
    return ge::GRAPH_SUCCESS;
  }
}