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

TEST(TestUtilsApi, TestFindNearestPower2) {
    uint64_t n1 = KernelUtils::FindNearestPower2(0);
    ASSERT_EQ(n1, 0);
    uint64_t n2 = KernelUtils::FindNearestPower2(1);
    ASSERT_EQ(n2, 1);
    uint64_t n3 = KernelUtils::FindNearestPower2(3);
    ASSERT_EQ(n3, 2);
}

TEST(TestUtilsApi, TestCalLog2) {
    uint64_t n = KernelUtils::CalLog2(8);
    ASSERT_EQ(n, 3);
}