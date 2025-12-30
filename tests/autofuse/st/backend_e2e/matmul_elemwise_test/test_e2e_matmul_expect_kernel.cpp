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
#include <gtest/gtest.h>
#include <cmath>
#include "tikicpulib.h"

class E2E_BackendMatmul_Code : public testing::Test, public testing::WithParamInterface<std::pair<std::vector<int>, std::vector<int>>> {
};

TEST_P(E2E_BackendMatmul_Code, CalculateCorrect) {
  uint8_t *x1 = (uint8_t *)AscendC::GmAlloc(8 * sizeof(uint8_t));
  AscendC::GmFree(x1);
}

INSTANTIATE_TEST_SUITE_P(CalcWithDifferentShape, E2E_BackendMatmul_Code,
    ::testing::Values(std::pair<std::vector<int>, std::vector<int>>{{2, 2, 2}, {3, 3, 3}}));