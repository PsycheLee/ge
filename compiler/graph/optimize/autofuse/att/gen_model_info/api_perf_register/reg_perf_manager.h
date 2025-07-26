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

#ifndef AUTOFUSE_REG_PERF_MANAGER_H
#define AUTOFUSE_REG_PERF_MANAGER_H

#include <string>
#include <map>
#include "base/base_types.h"
#include "gen_model_info/parser/tuning_space.h"
#include "platform/platform_infos_lite_def.h"
namespace att {
using MicroApiPerfTable = std::map<MicroApiType, std::vector<MicroApiPerf>>;
using GetVfFuncPerf = std::function<std::vector<MicroApiPerf>(std::vector<att::NodeInfo> &)>;
class RegPerfManager {
 public:
  static RegPerfManager &GetInstance();
  ~RegPerfManager() = default;
  void RegisterMicroApiPerfTable(const std::map<MicroApiType, std::vector<MicroApiPerf>> &vf_perf_table);
  void RegVfCallPerfFunc(GetVfFuncPerf func);
  GetVfFuncPerf GetVfCallPerfFunc();
  const MicroApiPerfTable &GetMicroApiPerfTable();
  RegPerfManager(const RegPerfManager &) = delete;
  RegPerfManager &operator=(const RegPerfManager &) = delete;

 private:
  RegPerfManager() = default;
  // 理论上和具体soc version有关，待后续稳定后收编到REG_ASC_IR
  MicroApiPerfTable vf_tables_;
  att::GetVfFuncPerf vf_call_perf_func_;
};

class MicroApiPerfRegister {
 public:
  explicit MicroApiPerfRegister(const MicroApiPerfTable &vf_table) {
    RegPerfManager::GetInstance().RegisterMicroApiPerfTable(vf_table);
  }
  ~MicroApiPerfRegister() = default;
  MicroApiPerfRegister(const MicroApiPerfRegister &other) = delete;
  MicroApiPerfRegister &operator=(const MicroApiPerfRegister &other) & = delete;
};

class VfCallPerfFuncRegister {
 public:
  explicit VfCallPerfFuncRegister(GetVfFuncPerf func) {
    RegPerfManager::GetInstance().RegVfCallPerfFunc(std::move(func));
  }
  ~VfCallPerfFuncRegister() = default;
  VfCallPerfFuncRegister(const VfCallPerfFuncRegister &other) = delete;
  VfCallPerfFuncRegister &operator=(const VfCallPerfFuncRegister &other) & = delete;
};
}  // namespace att

#define REG_MICRO_API_PERF(vf_table) \
  static auto g_register_vf_perf_##counter = att::MicroApiPerfRegister(vf_table)
#define REG_VF_CALL_FUNC(func) \
  static auto g_register_vf_call_perf_func_##counter = att::VfCallPerfFuncRegister(func)

#endif  // AUTOFUSE_REG_PERF_MANAGER_H
