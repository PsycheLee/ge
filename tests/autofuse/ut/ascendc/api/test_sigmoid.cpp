#include <cmath>
#include "gtest/gtest.h"
#include "tikicpulib.h"

using namespace AscendC;

#include "test_api_utils.h"
#include "utils.h"
#include "sigmoid.h"

constexpr double ExpectGen(const double x) {
  if (x >= 0) {
    return 1.0 / (1.0 + exp(-x));
  } else {
    double exp_x = exp(x);
    return exp_x / (1.0 + exp_x);
  }
}

class TestApiSigmoid32 : public testing::Test, public testing::WithParamInterface<size_t> {};
TEST_P(TestApiSigmoid32, Calc) {
  int size = this->GetParam();
  UnaryTest<float>(size, SigmoidExtend<float>, ExpectGen);
}

INSTANTIATE_TEST_SUITE_P(DiffLength, TestApiSigmoid32,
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
