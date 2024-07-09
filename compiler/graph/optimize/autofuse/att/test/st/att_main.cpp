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

#include <cstdlib>
#include <iostream>
#include "tiling_code_generator.h"

using namespace att;
int main() {
  TilingModelInfo modelInfos;
  ModelInfo modelInfo;
  modelInfo.vars.emplace_back("x");
  modelInfo.vars.emplace_back("y");
  modelInfo.vars.emplace_back("z");
  modelInfo.tilingCaseId = 1u;
  modelInfos.emplace_back(modelInfo);
  TilingCodeGenConfig config;
  config.path = "./";
  config.type = TilingImplType::HIGH_PERF;
  TilingCodeGenerator generator;
  if (generator.GenTilingCode(modelInfos, config) != SUCCESS) {
    std::cout << "GenTilingCode failed!" << std::endl;
    return 0;
  }
  std::cout << "Gen tiling code success!" << std::endl;
  
  auto ret = std::system("cp ../tiling_func_main.cpp ./");
  if (ret != 0) {
    std::cout << "Copy tiling_func_main.cpp failed!" << std::endl;
    return 0;
  }
  std::cout << "Copy tiling_func_main.cpp success!" << std::endl;

  ret = std::system("g++ tiling_func_main.cpp tiling_func.cpp -o tiling_func_main");
  if (ret != 0) {
    std::cout << "Compile tiling_func.cpp failed!" << std::endl;
    return 0;
  }
  std::cout << "Compile tiling_func.cpp success!" << std::endl;

  ret = std::system("./tiling_func_main");
  if (ret != 0) {
    std::cout << "execute tiling func failed!" << std::endl;
    return 0;
  }
  std::cout << "execute tiling func success!" << std::endl;
  return 0;
}