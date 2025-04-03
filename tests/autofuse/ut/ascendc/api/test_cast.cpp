/**
* Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
*/

/*!
* \file test_isfinite.cpp
* \brief
*/

#include <cmath>
#include "gtest/gtest.h"
#include "tikicpulib.h"

#include "test_api_utils.h"
#include "utils.h"
#include "cast.h"

using namespace AscendC;


constexpr int gen_index_two = 2;
constexpr int gen_index_three = 3;
constexpr int gen_index_five = 5;
constexpr int gen_index_div = 1000;
constexpr float gen_float_suffix = 0.12;

constexpr uint8_t CastGen(const int index) {
  return index % gen_index_two;
}

constexpr bool CastCompare(const float a, const float b) {
  auto diff = a - b;
  if (diff < -1e-5 || diff > 1e-5) {
    return false;
  }
  return true;
}

constexpr float ExpectGen(const int index, const float x) {
  return (float)index % gen_index_two;
}

class TestApiCastUint8 : public ::testing::Test, public testing::WithParamInterface<size_t> {
};

TEST_P(TestApiCastUint8, Calc) {
  const int size = this->GetParam();
  UnaryTest<uint8_t, float>(size, CastExtend<uint8_t, float>, ExpectGen, CastGen, CastCompare);
}

INSTANTIATE_TEST_SUITE_P(DiffLength, TestApiCastUint8,
                         ::testing::Values(
                           /* 1 block */ ONE_BLK_SIZE / sizeof(float),
                           /* 1 repeat */ ONE_REPEAT_BYTE_SIZE / sizeof(float),
                           /* max repeat */ MAX_REPEAT_NUM *ONE_REPEAT_BYTE_SIZE / sizeof(float),
                           /* less than 1 block */ (ONE_BLK_SIZE - sizeof(float)) / sizeof(float),
                           /* less than 1 repeat */ (ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) / sizeof(float),
                           /* less than max repeat */ (MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE / sizeof(float),
                           /* mix block, repeat, max repeat*/
                           ((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE + (ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) +
                             (ONE_BLK_SIZE - sizeof(float))) / sizeof(float)));
