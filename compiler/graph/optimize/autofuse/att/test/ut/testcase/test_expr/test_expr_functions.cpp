#include "gtest/gtest.h"
#include "base/base_expr.h"
#include "base/att_expr.h"

namespace att {
class UTExpr : public BaseExpr
{
 public:
  UTExpr() : BaseExpr() {}
  explicit UTExpr(const std::string& name) : BaseExpr(), name_(name) {}
  virtual ~UTExpr() {}
  virtual std::string Str() override { return name_;}
  virtual ExprType GetExprType() const override { return ExprType::EXPR_NONE; }
  virtual OperationType GetOpType() const override { return OperationType::OP_NONE; }
  Expr Replace(const std::map<Expr, Expr>& replaceVarsMap) override { return nullptr;}
  virtual Expr Simplify() override { return nullptr; }
  virtual bool Contains(const Expr& e) override { return false; }
  virtual bool Eq(const Expr& e) override { return false; }
  virtual std::vector<Expr> GetArgs() override { std::vector<Expr> res; return res; }
  virtual std::array<std::vector<Expr>, kSizeTwo> GetNonNegArgs() override
  {
    std::array<std::vector<Expr>, kSizeTwo> res;
    return res;
  }
  virtual std::vector<Expr> GetPrimaryArgs() override
  {
    std::vector<Expr> res;
    return res;
  }
  virtual bool ContainVar(const Expr& e) override { return false; }
  virtual bool IsNegative() override { return false; }
 private:
  std::string name_;
};

using UTExprPtr = std::shared_ptr<UTExpr>;

class ExprFuncUTest : public ::testing::Test {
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
    stub_x = std::make_shared<UTExpr>("test");
    x = Var("x");
    y = Var("y");
    null_y = nullptr;
  }

  void TearDown() override {
  }
  void DUMPS(const std::string& res)
  {
    std::cout << res << std::endl;
  }
  Expr stub_x;
  Expr x;
  Expr y;
  Expr null_y;
};

TEST_F(ExprFuncUTest, test_create_add)
{
  EXPECT_TRUE(Add(stub_x, y) != nullptr);
  EXPECT_EQ(Add(stub_x, y)->Str(), "(test + y)");
  EXPECT_TRUE(Add(stub_x, null_y) == nullptr);
  EXPECT_TRUE(Add(x, y) != nullptr);
  EXPECT_EQ(Add(x, y)->Str(), "(x + y)");
}

TEST_F(ExprFuncUTest, test_create_sub)
{
  EXPECT_TRUE(Sub(stub_x, y) != nullptr);
  EXPECT_EQ(Sub(stub_x, y)->Str(), "(test - y)");
  EXPECT_TRUE(Sub(stub_x, null_y) == nullptr);
  EXPECT_TRUE(Sub(x, y) != nullptr);
  EXPECT_EQ(Sub(x, y)->Str(), "(x - y)");
}

TEST_F(ExprFuncUTest, test_create_mul)
{
  EXPECT_TRUE(Mul(stub_x, y) != nullptr);
  EXPECT_EQ(Mul(stub_x, y)->Str(), "(test * y)");
  EXPECT_TRUE(Mul(stub_x, null_y) == nullptr);
  EXPECT_TRUE(Mul(x, y) != nullptr);
  EXPECT_EQ(Mul(x, y)->Str(), "(x * y)");
}

TEST_F(ExprFuncUTest, test_create_div)
{
  EXPECT_TRUE(Div(stub_x, y) != nullptr);
  EXPECT_EQ(Div(stub_x, y)->Str(), "(test / (y))");
  EXPECT_TRUE(Div(stub_x, null_y) == nullptr);
  EXPECT_TRUE(Div(x, y) != nullptr);
  EXPECT_EQ(Div(x, y)->Str(), "(x / (y))");
}

TEST_F(ExprFuncUTest, test_create_max)
{
  EXPECT_TRUE(Max(stub_x, y) != nullptr);
  EXPECT_EQ(Max(stub_x, y)->Str(), "Max(y, test)");
  EXPECT_TRUE(Max(stub_x, null_y) == nullptr);
  EXPECT_TRUE(Max(x, y) != nullptr);
  EXPECT_EQ(Max(x, y)->Str(), "Max(x, y)");
}

TEST_F(ExprFuncUTest, test_create_min)
{
  EXPECT_TRUE(Min(stub_x, y) != nullptr);
  EXPECT_EQ(Min(stub_x, y)->Str(), "Min(y, test)");
  EXPECT_TRUE(Min(stub_x, null_y) == nullptr);
  EXPECT_TRUE(Min(x, y) != nullptr);
  EXPECT_EQ(Min(x, y)->Str(), "Min(x, y)");
}

TEST_F(ExprFuncUTest, test_create_pow)
{
  EXPECT_TRUE(Pow(stub_x, y) != nullptr);
  EXPECT_EQ(Pow(stub_x, y)->Str(), "pow(test, y)");
  EXPECT_TRUE(Pow(stub_x, null_y) == nullptr);
  EXPECT_TRUE(Pow(x, y) != nullptr);
  EXPECT_EQ(Pow(x, y)->Str(), "pow(x, y)");
}

TEST_F(ExprFuncUTest, test_create_log)
{
  EXPECT_TRUE(Log(stub_x) != nullptr);
  EXPECT_EQ(Log(stub_x)->Str(), "Log(test)");
  EXPECT_TRUE(Log(stub_x, y) != nullptr);
  EXPECT_EQ(Log(stub_x, y)->Str(), "(Log(y) / (Log(test)))");
  EXPECT_TRUE(Log(stub_x, null_y) == nullptr);
  EXPECT_TRUE(Log(x, y) != nullptr);
  EXPECT_EQ(Log(x, y)->Str(), "(Log(y) / (Log(x)))");
}
} // namespace att