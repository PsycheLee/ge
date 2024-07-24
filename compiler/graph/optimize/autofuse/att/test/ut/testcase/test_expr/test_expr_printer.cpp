#include "gtest/gtest.h"
#include "base/base_expr.h"
#include "base/att_expr.h"
#include "base/expr_print_manager.h"
using namespace att;

class ExprPrintUTest : public ::testing::Test {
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
  }

  void TearDown() override {
  }
  void dumps(const std::string& res)
  {
    std::cout << res << std::endl;
  }
};

TEST_F(ExprPrintUTest, test_print_args)
{
  std::vector<Expr> args;
  args.emplace_back(Var("x"));
  args.emplace_back(Var("y"));
  EXPECT_EQ(PrintArgs(args, ", "), "x, y");
  args.emplace_back(Var("x"));
  EXPECT_EQ(PrintArgs(args, ", "), "x, y");
  EXPECT_NE(PrintArgs(args, ", "), "x, x, y");
}

TEST_F(ExprPrintUTest, test_print_add)
{
  std::vector<Expr> args;
  args.emplace_back(Var("x"));
  args.emplace_back(Var("y"));
  EXPECT_EQ(DefaultAddPrinter(args), "(x + y)");
  args.clear();
  args.emplace_back(Var("x"));
  args.emplace_back(Mul(IntImm(-1), Var("x")));
  EXPECT_EQ(DefaultAddPrinter(args), "(x - x)");

  args.clear();
  args.emplace_back(Var("x"));
  args.emplace_back(Pow(IntImm(2), Mul(IntImm(-1), Var("x"))));
  EXPECT_EQ(DefaultAddPrinter(args), "(pow(2, (-1 * x)) + x)");
}

TEST_F(ExprPrintUTest, test_print_mul)
{
  std::vector<Expr> args;
  args.emplace_back(Var("x"));
  args.emplace_back(Var("y"));
  EXPECT_EQ(DefaultMulPrinter(args), "(x * y)");
  args.clear();
  args.emplace_back(Var("x"));
  args.emplace_back(Mul(IntImm(-1), Var("x")));
  EXPECT_EQ(DefaultMulPrinter(args), "((-1 * x) * x)");

  args.clear();
  args.emplace_back(Var("x"));
  args.emplace_back(Pow(IntImm(2), Mul(IntImm(-1), Var("x"))));
  EXPECT_EQ(DefaultMulPrinter(args), "(pow(2, (-1 * x)) * x)");
}

TEST_F(ExprPrintUTest, test_print_max)
{
  std::vector<Expr> args;
  args.emplace_back(Var("x"));
  args.emplace_back(Var("y"));
  EXPECT_EQ(DefaultMaxPrinter(args), "max(x, y)");
  args.emplace_back(Var("z"));
  EXPECT_EQ(DefaultMaxPrinter(args), "max(max(x, y), z)");
}

TEST_F(ExprPrintUTest, test_print_min)
{
  std::vector<Expr> args;
  args.emplace_back(Var("x"));
  args.emplace_back(Var("y"));
  EXPECT_EQ(DefaultMinPrinter(args), "min(x, y)");
  args.emplace_back(Var("z"));
  EXPECT_EQ(DefaultMinPrinter(args), "min(min(x, y), z)");
}

TEST_F(ExprPrintUTest, test_print_log)
{
  std::vector<Expr> args;
  args.emplace_back(Var("x"));
  EXPECT_EQ(DefaultLogPrinter(args), "log(x)");
}

TEST_F(ExprPrintUTest, test_print_pow)
{
  std::vector<Expr> args;
  args.emplace_back(Var("x"));
  args.emplace_back(Var("y"));
  EXPECT_EQ(DefaultPowPrinter(args), "pow(x, y)");
}