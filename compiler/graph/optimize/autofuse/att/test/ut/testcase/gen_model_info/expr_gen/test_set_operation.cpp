#include <iostream>
#include "gtest/gtest.h"
#include "expr_gen/set_operation.h"
#include "axes_priority_reg/axes_priority_reg.h"

namespace att{
class TestSetOperation : public ::testing::Test {
 public:
  static void TearDownTestCase()
  {
    std::cout << "Test end." << std::endl;
  }
  static void SetUpTestCase()
  {
    std::cout << "Test begin." << std::endl;
  }
  void SetUp() override {
     // Code here will be called immediately after the constructor (right
     // before each test).
  }

  void TearDown() override {
     // Code here will be called immediately after each test (right
     // before the destructor).
  }
};

TEST_F(TestSetOperation, case0)
{
  DimRange dim;
  dim.lower_bound = CreateExpr(0);
  dim.upper_bound = CreateExpr(0);
  Coordinates coord = {dim};
  TensorRange range = {coord};
  SetOperation set_operation;
  Expr res = set_operation.SetComputation(range);
  EXPECT_TRUE(res == 0);
}
} // namespace att