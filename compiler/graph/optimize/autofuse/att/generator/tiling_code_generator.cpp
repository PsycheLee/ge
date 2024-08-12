/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2024 All rights reserved.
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

#include "tiling_code_generator.h"
#include <nlohmann/json.hpp>
#include "high_perf_tiling_code_gen_impl.h"
#include "log.h"
namespace att {
Status TilingCodeGenerator::GenTilingCode(const TilingModelInfo &model_infos, const TilingCodeGenConfig &config) {
  ATTLOGI("Start to gen tiling code.");
  TilingCodeGenImplPtr impl = CreateTilingCodeGenImpl(config);
  if (impl == nullptr) {
    ATTLOGE(FAILED, "Create tiling code gen impl failed, type[%d].",
      static_cast<int32_t>(config.type));
    return FAILED;
  }
  return impl->GenTiling(model_infos);
}

TilingCodeGenImplPtr TilingCodeGenerator::CreateTilingCodeGenImpl(
  const TilingCodeGenConfig &config) {
  TilingCodeGenImplPtr impl;
  if (config.type == TilingImplType::HIGH_PERF) {
    impl = std::shared_ptr<HighPerfTilingCodeGenImpl>(
      new (std::nothrow) HighPerfTilingCodeGenImpl(config.path));
  }
  return impl;
}
} // namespace att

// just for compile task, delete after
#if !defined (RUN_TEST)
int32_t main(int32_t argc, char* argv[]) {
  (void)argc;
  (void)argv;
  att::TilingModelInfo model_infos;
  att::TilingCodeGenConfig config;
  att::TilingCodeGenerator tiling_code_generator;
  (void)tiling_code_generator.GenTilingCode(model_infos, config);
  return 0;
}
#endif