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

#include <iostream>
#include "tiling_data.h"
using namespace att;
int main() {
  TilingData tilingData;
  tilingData.m_size = 1024;
  tilingData.n_size = 2048;
  tilingData.CORENUM = 20;
  tilingData.L1 = 1024 * 1024;
  tilingData.L0A = 64 * 1024;
  tilingData.L0B = 64 * 1024;
  tilingData.L0C = 128 * 1024;
  // tilingData.z = 0;
  const auto status = GetTiling(tilingData, 0u);
  if ((status == SUCCESS)) {
    std::cout << "basem"<< " = " << tilingData.basem_size << std::endl;
    std::cout << "basen"<< " = " << tilingData.basen_size << std::endl;
    std::cout << "tilem"<< " = " << tilingData.tilem_size << std::endl;
    std::cout << "tilen"<< " = " << tilingData.tilen_size << std::endl;
    std::cout << "stepn"<< " = " << tilingData.stepn_size << std::endl;
    std::cout << "stepm"<< " = " << tilingData.stepm_size << std::endl;
    std::cout << "tiling func execute success." << std::endl;
    return 0;
  }
  std::cout << "tiling func execute failed." << std::endl;
  return -1;
}