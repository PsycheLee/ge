#include <cmath>
#include "gtest/gtest.h"
#include "tikicpulib.h"

using namespace AscendC;

#include "test_api_utils.h"
#include "utils.h"
#include "reciprocal.h"

class TestApiReciprocal32 : public testing::Test, public testing::WithParamInterface<size_t> {};
TEST_P(TestApiReciprocal32, Calc) {
  int size = this->GetParam();
  UnaryTest<float>(size, ReciprocalExtend<float>,
          [](double x){ return 1.0 / x;});
}

INSTANTIATE_TEST_SUITE_P(DiffLength, TestApiReciprocal32,
         ::testing::Values(
             /* 1 block */ ONE_BLK_SIZE / sizeof(float),
             /* 1 repeat */ ONE_REPEAT_BYTE_SIZE / sizeof(float),
             /* max repeat */ MAX_REPEAT_NUM *ONE_REPEAT_BYTE_SIZE / sizeof(float),
             /* less than 1 block */ (ONE_BLK_SIZE - sizeof(float)) / sizeof(float),
             /* less than 1 repeat */ (ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) / sizeof(float),
             /* less than max repeat */ (MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE / sizeof(float),
             /* mix block, repeat, max repeat*/
                 ((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE + (ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) +
                  (ONE_BLK_SIZE - sizeof(float))) /
                 sizeof(float)));

class TestApiReciprocal16 : public testing::Test, public testing::WithParamInterface<size_t> {};
TEST_P(TestApiReciprocal16, Calc) {
  int size = this->GetParam();
  UnaryTest<half>(size, ReciprocalExtend<half>,
          [](double x){ return 1.0 / x;});
}

INSTANTIATE_TEST_SUITE_P(DiffLength, TestApiReciprocal16,
        ::testing::Values(
            /* 1 block */ ONE_BLK_SIZE / sizeof(half),
            /* 1 repeat */ ONE_REPEAT_BYTE_SIZE / sizeof(half),
            /* max repeat */ MAX_REPEAT_NUM *ONE_REPEAT_BYTE_SIZE / sizeof(half),
            /* less than 1 block */ (ONE_BLK_SIZE - sizeof(half)) / sizeof(half),
            /* less than 1 repeat */ (ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) / sizeof(half),
            /* less than max repeat */ (MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE / sizeof(half),
            /* mix block, repeat, max repeat*/
                ((MAX_REPEAT_NUM - 1) * ONE_REPEAT_BYTE_SIZE + (ONE_REPEAT_BYTE_SIZE - ONE_BLK_SIZE) +
                 (ONE_BLK_SIZE - sizeof(half))) /
                sizeof(half)));
