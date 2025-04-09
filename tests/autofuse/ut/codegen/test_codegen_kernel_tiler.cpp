#include "gtest/gtest.h"
#include "ascir_ops.h"
#include "codegen_kernel.h"

using namespace ge::ops;
using namespace codegen;
using namespace ge::ascir_op;
using namespace testing;


class TilerTest : public ::testing::Test {
protected:
  void SetUp() override {}
  void TearDown() override {}
};


/**
 * @tc.name  : Size_ShouldReturnConstExpr_WhenSizeIsConstExpr
 * @tc.number: Size_Test_001
 * @tc.desc  : Test Size method when size is a const expression.
 */
TEST_F(TilerTest, Size_ShouldReturnConstExpr_WhenSizeIsConstExpr) {
  ascir::SizeExpr size = ge::Symbol(10);
  codegen::Tiler tiler;
  EXPECT_EQ(tiler.Size(size, false), "10");
}

/**
 * @tc.name  : Size_ShouldReturnIntCastedConstExpr_WhenSizeIsRational
 * @tc.number: Size_Test_002
 * @tc.desc  : Test Size method when size is a rational const expression.
 */
TEST_F(TilerTest, Size_ShouldReturnIntCastedConstExpr_WhenSizeIsRational) {
  ascir::SizeExpr size = ge::sym::Rational(3, 2);
  codegen::Tiler tiler;
  EXPECT_EQ(tiler.Size(size, false), "((uint32_t)(int32_t)Rational(3 , 2))");
}

/**
 * @tc.name  : ActualSize_ShouldReturnConstExpr_WhenSizeIsConstExpr
 * @tc.number: ActualSize_Test_001
 * @tc.desc  : Test ActualSize method when size is a const expression.
 */
TEST_F(TilerTest, ActualSize_ShouldReturnConstExpr_WhenSizeIsConstExpr) {
  ascir::SizeExpr size = ge::Symbol(10);
  codegen::Tiler tiler;
  EXPECT_EQ(tiler.ActualSize(size, false), "10");
}

/**
 * @tc.name  : ActualSize_ShouldReturnIntCastedConstExpr_WhenSizeIsRational
 * @tc.number: ActualSize_Test_001
 * @tc.desc  : Test ActualSize method when size is a rational const expression.
 */
TEST_F(TilerTest, ActualSize_ShouldReturnIntCastedConstExpr_WhenSizeIsRational) {
  ascir::SizeExpr size = ge::sym::Rational(3, 2);
  codegen::Tiler tiler;
  EXPECT_EQ(tiler.ActualSize(size, false), "((uint32_t)(int32_t)Rational(3 , 2))");
}