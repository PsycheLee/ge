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
  virtual std::string Str() const override { return name_;}
  virtual ExprType GetExprType() const override { return ExprType::EXPR_NONE; }
  virtual OperationType GetOpType() const override { return OperationType::OP_NONE; }
  Expr Replace(const std::map<Expr, Expr>& replaceVarsMap) const override { return nullptr;}
  virtual Expr Simplify() const override { return nullptr; }
  virtual bool Contains(const Expr& e) const override { return false; }
  virtual bool Eq(const Expr& e) const override { return false; }
  virtual std::vector<Expr> GetArgs() const override { std::vector<Expr> res; return res; }
  virtual std::array<std::vector<Expr>, kSizeTwo> GetNonNegArgs() const override
  {
    std::array<std::vector<Expr>, kSizeTwo> res;
    return res;
  }
  virtual std::vector<Expr> GetPrimaryArgs() const override
  {
    std::vector<Expr> res;
    return res;
  }
  virtual bool ContainVar(const Expr& e) const override { return false; }
  virtual bool IsNegative() const override { return false; }
  virtual std::shared_ptr<BaseExpr> CreateFunc(const std::string &func_name,
                                               const std::vector<std::shared_ptr<BaseExpr>> &args) const
  {
    return nullptr;
  }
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

TEST_F(ExprFuncUTest, test_create_ceil) {
  Expr arg = nullptr;
  EXPECT_TRUE(Ceiling(arg) == nullptr);
  auto expr = Ceiling(stub_x);
  EXPECT_TRUE(expr == nullptr);

}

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
  EXPECT_EQ(Log(stub_x)->Str(), "log(test)");
  EXPECT_TRUE(Log(stub_x, y) != nullptr);
  EXPECT_EQ(Log(stub_x, y)->Str(), "(log(y) / (log(test)))");
  EXPECT_TRUE(Log(stub_x, null_y) == nullptr);
  EXPECT_TRUE(Log(x, y) != nullptr);
  EXPECT_EQ(Log(x, y)->Str(), "(log(y) / (log(x)))");
}

TEST_F(ExprFuncUTest, test_ceil) {
  auto expr1 = Div(Var("x"), Var("y"));
  auto expr2 = Ceiling(expr1);
  auto expr3 = Mul(Var("x"), expr2);
  std::cout << expr3->Str() << std::endl;
  auto expr4 = Mul(Var("x"), expr1);
  EXPECT_FALSE(expr3->Eq(expr4));
  auto non_neg_args = expr3->GetNonNegArgs();
  for (auto arg : non_neg_args[0]) {
    std::cout << "non_neg: " << arg->Str() << std::endl;
  }
  for (auto arg : non_neg_args[1]) {
    std::cout << "non_neg: " << arg->Str() << std::endl;
  }

  auto args = expr3->GetPrimaryArgs();
  for (auto arg : args) {
    std::cout << arg->Str() << std::endl;
  }
  EXPECT_EQ(args.size(), 3);
  expr3 = expr3->Replace({{Var("x"), Mul(IntImm(16),Var("x_aligned"))}});
  std::cout << expr3->Str() << std::endl;
  auto expr5 = Mul(Add(Var("x"), Var("y")), Var("x"));
  EXPECT_TRUE(expr5->ContainVar(Var("x")));
  std::cout << expr5->Str() << std::endl;
  args = expr5->GetPrimaryArgs();
  for (auto arg : args) {
    std::cout << arg->Str() << std::endl;
  }
}
} // namespace att