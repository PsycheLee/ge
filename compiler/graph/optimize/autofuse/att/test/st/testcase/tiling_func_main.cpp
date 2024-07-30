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
  // tilingData.x = 10;
  // tilingData.y = 5;
  // tilingData.z = 0;
  const auto status = GetTiling(tilingData, 1u);
  // if ((status != SUCCESS) || (tilingData.z != 15u)) {
  //   // std::cout << "status: " << status << ", " << "z: " << tilingData.z << std::endl;
  //   // std::cout << "tiling func execute failed." << std::endl;
  //   return -1;
  // }
  // std::cout << "tiling func execute success." << std::endl;
  return 0;
}