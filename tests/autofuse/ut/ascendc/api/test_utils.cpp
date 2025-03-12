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

TEST(TestUtilsApi, TestGetAxesIndices) {

    int64_t axes_indices[2] = {0};
    int64_t block_idx = 1;
    int64_t block_former = 10;
    int64_t prod_idx = block_idx * block_former;
    int64_t total_dims[2] = {20, 5};
    int64_t total_product = 100;
    KernelUtils::GetAxesIndices(axes_indices, prod_idx, total_dims, total_product);
    ASSERT_EQ(axes_indices[0], 2);
    ASSERT_EQ(axes_indices[1], 0);
}

TEST(TestUtilsApi, TestUpdateAxesIndices) {
    int64_t axes_indices[2] = {2, 0};
    int64_t total_dims[2] = {20, 5};
    KernelUtils::UpdateAxesIndices(axes_indices, total_dims);
    ASSERT_EQ(axes_indices[0], 2);
    ASSERT_EQ(axes_indices[1], 1);
}

TEST(TestUtilsApi, TestGetGmOffset) {
    int64_t axes_indices[2] = {2, 0};
    int64_t total_strides[2] = {32, 8};
    int64_t gm_offset = KernelUtils::GetGmOffset(axes_indices, total_strides);
    ASSERT_EQ(gm_offset, 64);
}