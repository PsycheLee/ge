#include "gtest/gtest.h"
#include "base/base_expr.h"
#include "base/att_expr.h"
#include <symengine/functions.h>
#include <symengine/simplify.h>
#include <symengine/integer.h>
#include <symengine/assumptions.h>
#include <symengine/real_double.h>
using namespace att;

class ExprUTest : public ::testing::Test {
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
  void DUMPS(const std::string& res)
  {
    std::cout << res << std::endl;
  }
};

TEST_F(ExprUTest, test_contains_var)
{
  Expr m_size = Var("m_size");
  auto m_size_args = m_size->GetArgs();
  EXPECT_TRUE(m_size_args.empty());
  Expr base_log = Log(Var("m_size"));
  auto base_log_args = base_log->GetArgs();
  for (auto& arg : base_log_args) {
    DUMPS(arg->Str());
  }
  Expr log_expr = Log(IntImm(2), Var("m_size"));
  auto args = log_expr->GetNonNegArgs();
  for (auto& arg : args[0]) {
    DUMPS(arg->Str());
  }
  for (auto& arg : args[1]) {
    DUMPS(arg->Str());
  }
  EXPECT_TRUE(log_expr->Contains(Var("m")));
  EXPECT_FALSE(log_expr->ContainVar(Var("m")));
  EXPECT_TRUE(log_expr->ContainVar(Var("m_size")));
  EXPECT_TRUE(log_expr->ContainVar(IntImm(2)));
  Expr max_expr = Max(Mul(Var("tilem_size"), IntImm(2)), Sub(Var("mm_size"), Var("basem_size")));
  EXPECT_TRUE(max_expr->Contains(Var("m")));
  EXPECT_FALSE(max_expr->ContainVar(Var("m")));
  EXPECT_FALSE(max_expr->ContainVar(Var("m_size")));
  EXPECT_TRUE(max_expr->ContainVar(Var("tilem_size")));
}

TEST_F(ExprUTest, create_expr)
{
  Expr r0 = Var("");
  EXPECT_EQ(r0, nullptr);
  // EXPECT_FALSE(r0->expr_.is_null());
  // EXPECT_EQ(r0->Str(), "");
  Expr r1 = Add(Var("x"), r0);
  Expr r2 = IntImm(0u);
  EXPECT_EQ(r2->Str(), "0");
}

TEST_F(ExprUTest, printer) 
{
  Expr expr = Add(Var("x"), Var("y"));
  EXPECT_EQ(expr->Str(), "(x + y)");

  auto r = Div(IntImm(12), Pow(IntImm(195), Div(IntImm(1), IntImm(2))));
  EXPECT_EQ(r->Str(), "((double)(4)/(double)(65) * sqrt(195))");

  auto r1 = Add(Mul(IntImm(-1), Var("x")), Var("y"));
  EXPECT_EQ(r1->Str(), "(y - x)");

  auto r2 = Add(Var("x"), Var("x"));
  EXPECT_EQ(r2->Str(), "(2 * x)");

  auto r3 = Add(Add(Var("x"), Var("z")), Var("y"));
  EXPECT_EQ(r3->Str(), "(x + y + z)");

  auto r4 = Mul(Mul(Var("x"), Var("y")), Mul(Var("z"), Var("x")));
  EXPECT_EQ(r4->Str(), "((x * x) * y * z)");

  auto r5 = Div(Var("(x/y)"), Var("(y/z)"));
  EXPECT_EQ(r5->Str(), "((x/y) / ((y/z)))");

  auto r6 = Div(Div(Var("x"), Var("y")), Div(Var("y"), Var("z")));
  EXPECT_EQ(r6->Str(), "(x * z / ((y * y)))");

  auto r7 = Log(Var("x"), Var("y"));
  EXPECT_EQ(r7->Str(), "(log(y) / (log(x)))");

  auto r8 = Add(Pow(Var("x"), IntImm(-2)), Var("y"));
  EXPECT_EQ(r8->Str(), "(pow(x, -2) + y)");

  auto r9 = Sub(Var("x"), Var("y"));
  EXPECT_EQ(r9->Str(), "(x - y)");

  auto r10 = Sub(Pow(Var("x"), IntImm(-1)), Pow(Var("y"), IntImm(1)));
  EXPECT_EQ(r10->Str(), "(pow(x, -1) - y)");

  auto r11 = Max(Max(Var("x"), Var("y")), Var("z"));
  EXPECT_EQ(r11->Str(), "Max(Max(x, y), z)");

  auto r12 = Min(Min(Var("x"), Var("y")), Var("z"));
  EXPECT_EQ(r12->Str(), "Min(Min(x, y), z)");

  auto r13 = Max(Mul(Var("x"), IntImm(4)), Mul(Var("x"), IntImm(2)));
  EXPECT_EQ(r13->Str(), "Max((2 * x), (4 * x))");

  auto r14 = Sub(Var("x"), Mul(IntImm(-2), Var("y")));
  EXPECT_EQ(r14->Str(), "((2 * y) + x)");

  auto r15 = Mul(IntImm(-2), Var("y"));
  EXPECT_EQ(r15->Str(), "(-2 * y)");

  auto r16 = Add(Var("x"), Mul(IntImm(-2), Var("y")));
  EXPECT_EQ(r16->Str(), "(x - (2 * y))");
}

TEST_F(ExprUTest, vars_replace) 
{
  auto expr = Add(Var("x"), Var("y"));
  auto new_expr = expr->Replace({{Var("x"), Var("z")}});
  EXPECT_EQ(new_expr->Str(), "(y + z)");

  auto r0 = Mul(Add(Var("x"), Var("y")), Mul(Var("y"), Var("z")));
  auto new_r0 = r0->Replace({{Add(Var("x"), Var("y")), Var("y")}});
  EXPECT_EQ(new_r0->Str(), "((y * y) * z)");

  auto r1 = Log(Var("x"), Var("y"));
  auto new_r1 = r1->Replace({{Var("x"), Var("y")}});
  EXPECT_EQ(new_r1->Str(), "1");

  auto r2 = Max(Max(Var("x"), Add(Var("y"), IntImm(2))), Var("z"));
  auto new_r2 = r2->Replace({{Var("x"), Add(Var("y"), IntImm(2))}});
  EXPECT_EQ(new_r2->Str(), "Max(z, (2 + y))");

  auto r3 = Mul(Add(Var("x"), Var("y")), Add(Var("y"), Var("z")));
  auto new_r3 = r3->Replace({{Var("y"), Var("m")}});
  EXPECT_EQ(new_r3->Str(), "((m + x) * (m + z))");
}

TEST_F(ExprUTest, contains_vars) 
{
  auto expr = Add(Var("x"), Var("y"));
  EXPECT_TRUE(expr->Contains(Var("x")));
  EXPECT_TRUE(expr->Contains(Var("y")));
  EXPECT_TRUE(expr->Contains(Add(Var("y"), Var("x"))));

  auto expr0 = Mul(Add(Var("x"), IntImm(2)), Pow(Var("x"), IntImm(2)));
  DUMPS(expr0->Str());
  EXPECT_TRUE(expr0->Contains(Var("x")));
  EXPECT_TRUE(expr0->Contains(IntImm(2)));
  EXPECT_TRUE(expr0->Contains(Pow(Var("x"), IntImm(2))));
  EXPECT_TRUE(expr0->Contains(Pow(Var("x"), IntImm(1))));  // pow(x, 1) == x
  EXPECT_FALSE(expr0->Contains(Var("y")));
  EXPECT_TRUE(expr0->Contains(Var("(2 + x)")));
  EXPECT_FALSE(expr0->Contains(Var("(x + 2)")));

  auto expr1 = Sub(Var("x"), Var("y"));
  EXPECT_TRUE(expr1->Contains(Var("x")));
}

TEST_F(ExprUTest, get_expr_type) 
{
  auto expr0 = Add(Var("x"), Var("y"));
  EXPECT_EQ(expr0->GetExprType(), ExprType::EXPR_OPERATION);
  EXPECT_EQ(expr0->GetOpType(), OperationType::OP_ADD);
  
  auto expr1 = Sub(Var("x"), Var("y"));
  EXPECT_EQ(expr1->GetOpType(), OperationType::OP_ADD);

  auto expr2 = Div(Var("x"), Var("y"));
  EXPECT_EQ(expr2->GetOpType(), OperationType::OP_MUL);

  auto expr3 = Log(Var("x"), Var("y"));
  EXPECT_EQ(expr3->GetOpType(), OperationType::OP_MUL);

  auto expr4 = Pow(Var("x"), Var("y"));
  EXPECT_EQ(expr4->GetOpType(), OperationType::OP_POW);

  auto expr5 = Max(Var("x"), Var("y"));
  EXPECT_EQ(expr5->GetOpType(), OperationType::OP_MAX);

  auto expr_min = Min(Var("x"), Var("y"));
  EXPECT_EQ(expr_min->GetOpType(), OperationType::OP_MIN);

  auto expr6 = Log(Var("x"));
  EXPECT_EQ(expr6->GetOpType(), OperationType::OP_LOG);

  auto expr7 = IntImm(1);
  EXPECT_EQ(expr7->GetOpType(), OperationType::OP_NONE);
  EXPECT_EQ(expr7->GetExprType(), ExprType::EXPR_CONSTANT);

  auto expr8 = Rational(1, 2);
  EXPECT_EQ(expr8->GetOpType(), OperationType::OP_NONE);
  EXPECT_EQ(expr8->GetExprType(), ExprType::EXPR_CONSTANT);

  auto expr9 = Var("x/y");
  EXPECT_EQ(expr9->GetOpType(), OperationType::OP_NONE);
  EXPECT_EQ(expr9->GetExprType(), ExprType::EXPR_VARIABLE);
}

TEST_F(ExprUTest, get_args)
{
  auto expr0 = Mul(IntImm(2), Var("x"));
  auto expr0_args = expr0->GetArgs();
  EXPECT_EQ(expr0_args.size(), 2);
  for (auto arg : expr0_args) {
    EXPECT_TRUE(expr0->Contains(arg));
  }
  EXPECT_TRUE(expr0->Eq(Mul(expr0_args[0], expr0_args[1])));

  auto expr1 = Mul(Mul(IntImm(-2), Var("x")), Mul(Var("x"), Var("y")));
  auto expr1_args = expr1->GetArgs();
  EXPECT_EQ(expr1_args.size(), 3);
  for (auto arg : expr1_args) {
    EXPECT_TRUE(expr1->Contains(arg));
  }
  EXPECT_TRUE(expr1->Eq(Mul(Mul(expr1_args[0], expr1_args[1]), expr1_args[2])));
  bool has_negative{false};
  for (auto arg : expr1_args) {
    if (arg->IsNegative()) {
      has_negative = true;
    }
  }
  EXPECT_FALSE(has_negative);

  auto expr2 = Sub(Var("x"), Var("y"));
  auto expr2_args = expr2->GetArgs();
  EXPECT_EQ(expr2_args.size(), 2);
  for (auto& arg : expr2_args) {
    if (!arg->IsNegative()) {
      EXPECT_TRUE(expr2->Contains(arg));
    }
  }  

  auto expr3 = Sub(Var("x"), Var("-y"));
  auto expr3_args = expr3->GetArgs();
  EXPECT_EQ(expr3_args.size(), 2);
  DUMPS(expr3->Str());
  for (auto& arg : expr3_args) {
    if (!arg->IsNegative()) {
      EXPECT_TRUE(expr3->Contains(arg));
    }
  }

  auto expr4 = Div(Var("x"), Var("y"));
  auto expr4_args = expr4->GetArgs();
  EXPECT_EQ(expr4_args.size(), 2);
  for (auto& arg : expr4_args) {
    if (!arg->IsNegative()) {
      EXPECT_TRUE(expr4->Contains(arg));
    }
  }

  has_negative = false;
  for (auto arg : expr4_args) {
    if (arg->IsNegative()) {
      has_negative = true;
    }
  }
  EXPECT_TRUE(has_negative);
}

TEST_F(ExprUTest, get_positive_args)
{
  auto expr0 = Mul(IntImm(2), Var("x"));
  auto expr0_args = expr0->GetNonNegArgs();
  EXPECT_TRUE(expr0_args[1].empty());
  EXPECT_EQ(expr0_args[0].size(), 2);
  EXPECT_TRUE(expr0->Contains(expr0_args[0][0]));
  EXPECT_TRUE(expr0->Eq(Mul(expr0_args[0][0], expr0_args[0][1])));

  auto expr1 = Mul(Mul(IntImm(-2), Var("x")), Mul(Var("x"), Var("y")));
  auto expr1_args = expr1->GetNonNegArgs();
  EXPECT_TRUE(expr1_args[1].empty());
  EXPECT_EQ(expr1_args[0].size(), 3);
  for (auto arg : expr1_args[0]) {
    EXPECT_TRUE(expr1->Contains(arg));
  }
  auto new_expr1 = Mul(Mul(expr1_args[0][0], expr1_args[0][1]), expr1_args[0][2]);
  EXPECT_TRUE(expr1->Eq(new_expr1));

  auto expr2 = Sub(Var("x"), Var("y"));
  auto expr2_args = expr2->GetNonNegArgs();
  EXPECT_EQ(expr2_args[0].size(), 1);
  EXPECT_EQ(expr2_args[1].size(), 1);
  EXPECT_TRUE(expr2->Contains(expr2_args[0][0]));
  EXPECT_TRUE(expr2->Contains(expr2_args[1][0]));
  EXPECT_TRUE(expr2->Eq(Sub(expr2_args[0][0], expr2_args[1][0])));
}

TEST_F(ExprUTest, div_int_0)
{
  auto expr0 = IntImm(2);
  auto expr1 = IntImm(0);
  EXPECT_EQ(Div(expr0, Mul(expr0, expr1)), nullptr);
}

TEST_F(ExprUTest, div_double_0)
{
  auto expr0 = DoubleImm(2);
  auto expr1 = DoubleImm(0.0);
  EXPECT_EQ(Div(expr0, Mul(expr0, expr1)), nullptr);
}

TEST_F(ExprUTest, simplify)
{
  auto expr0 = Mul(IntImm(2), Var("x"));
  auto expr0_new = expr0->Simplify();
  EXPECT_TRUE(expr0->Eq(expr0_new));

  auto expr1 = Mul(Mul(IntImm(-2), Var("x")), Mul(Var("x"), Var("y")));
  auto expr1_new = expr1->Simplify();
  EXPECT_TRUE(expr1->Eq(expr1_new));

  auto expr2 = Max(IntImm(0), Var("x", true, true));
  auto expr2_new = expr2->Simplify();
  EXPECT_FALSE(expr2->Eq(Var("x", true, true)));
  
  auto expr3 = Max(Mul(IntImm(2), Var("x", true, true)), Mul(IntImm(4), Var("x", true, true)));
  auto expr3_new = expr3->Simplify();
  EXPECT_FALSE(expr3->Eq(Mul(IntImm(4), Var("x", true, true))));

  auto expr4 = Max(IntImm(-1), Var("x", true, true));
  auto expr4_new = expr4->Simplify();
  DUMPS(expr4_new->Str());
  EXPECT_TRUE(expr4_new->Eq(Var("x")));
  // auto sym_expr4 = std::dynamic_pointer_cast<AttExpr>(expr4);
  // auto x = SymEngine::symbol("x");
  // auto a = SymEngine::Assumptions({SymEngine::Gt(x, SymEngine::integer(1)), SymEngine::integers()->contains(x)});
  // auto sym_expr = SymEngine::max({x, SymEngine::integer(0)});
  // EXPECT_TRUE(SymEngine::is_true(a.is_positive(x)));
  // auto r = SymEngine::simplify(sym_expr, &a);
  // DUMPS(r->__str__());
}

TEST_F(ExprUTest, create_func) {
  Expr expr = Var("a");
  Expr r = expr->CreateFunc("myfunc", {Var("x"), Var("y")});
  EXPECT_TRUE(r->GetOpType() == OperationType::OP_SELF_DEFINED_FUNC);
}

// int main()
// {
//   ::testing::InitGoogleTest();
//   return RUN_ALL_TESTS();
// }
