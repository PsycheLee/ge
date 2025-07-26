/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025 All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "reg_perf_manager.h"

namespace att {
RegPerfManager &RegPerfManager::GetInstance() {
  static RegPerfManager instance;
  return instance;
}

const MicroApiPerfTable &RegPerfManager::GetMicroApiPerfTable() {
  return vf_tables_;
}

void RegPerfManager::RegVfCallPerfFunc(att::GetVfFuncPerf func) {
  vf_call_perf_func_ = std::move(func);
}

void RegPerfManager::RegisterMicroApiPerfTable(const std::map<MicroApiType, std::vector<MicroApiPerf>> &vf_perf_table) {
  vf_tables_ = vf_perf_table;
}

GetVfFuncPerf RegPerfManager::GetVfCallPerfFunc() {
  return vf_call_perf_func_;
}
}  // namespace att
