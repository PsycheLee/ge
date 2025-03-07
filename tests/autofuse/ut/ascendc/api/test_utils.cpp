#include "gtest/gtest.h"

#include "tikicpulib.h"
#include "kernel_operator.h"
using namespace AscendC;

#include "utils.h"

class TestUtilsApi: public testing::Test {};
TEST(TestUtilsApi, TestCeilRational) {
    ASSERT_EQ(Ceiling(1.1f), 2);
    ASSERT_EQ((32 * Ceiling(Rational(1, 32) * 31)), 32);
    ASSERT_EQ((32 * Ceiling(Rational(1, 32) * 60)), 64);
}
