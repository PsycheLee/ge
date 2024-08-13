#include "gtest/gtest.h"
#include "base/base_expr.h"
#include "base/att_expr.h"
#include "base/model_info.h"
#include <iostream>
#ifdef RUN_TEST
#define private public
#include "generator/preprocess/args_replace.h"
#endif 
using namespace att;

class ArgsReplaceUtest : public ::testing::Test {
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

VarInfo StubVarInfo(const uint32_t align,
                    const Expr& parent_size, bool do_search)
{
  VarInfo info;
  info.align = align;
  info.from_axis_size = {parent_size};
  info.do_search = do_search;
  return info;
}

TEST_F(ArgsReplaceUtest, test_support_expr_type)
{
  ExprInfoMap expr_info_map;
  ArgsReplacer args_replacer(expr_info_map);
  Expr basem = Var("basem");
  Expr stepm = Var("stepm");
  Expr false_expr1 = Sub(stepm, basem);
  auto res = args_replacer.IsSupportedEqCons(false_expr1);
  EXPECT_FALSE(res);
  Expr false_expr2 = Mul(stepm, basem);
  res = args_replacer.IsSupportedEqCons(false_expr2);
  EXPECT_FALSE(res);
  Expr true_expr3 = Div(stepm, basem);
  res = args_replacer.IsSupportedEqCons(true_expr3);
  EXPECT_TRUE(res);
  Expr tilem = Var("tilem");
  Expr false_expr4 = Div(tilem, Div(stepm,basem));
  res = args_replacer.IsSupportedEqCons(false_expr4);
  EXPECT_FALSE(res);
  Expr false_expr5 = Div(stepm, IntImm(5));
  res = args_replacer.IsSupportedEqCons(false_expr5);
  EXPECT_FALSE(res);
  Expr false_expr6 = Div(stepm, Mul(basem, IntImm(2)));
  res = args_replacer.IsSupportedEqCons(false_expr6);
  EXPECT_FALSE(res);
}

TEST_F(ArgsReplaceUtest, test_init)
{
  ExprInfoMap expr_info_map;
  Expr basem = Var("basem");
  Expr stepm = Var("stepm");
  Expr tilem = Var("tilem");
  std::map<std::string, std::vector<Expr>> eq_exprs;
  eq_exprs["is_no_tail"].emplace_back(Div(stepm, basem));
  eq_exprs[g_father_to_child_no_tail].emplace_back(Div(stepm, basem));
  ArgsReplacer args_replacer(expr_info_map);
  bool res = args_replacer.InitWithEqCons(eq_exprs);
  EXPECT_FALSE(res);
  eq_exprs.clear();
  args_replacer.Reset();
  Expr false_expr = Div(stepm, Mul(basem, IntImm(2)));
  eq_exprs[g_father_to_child_no_tail].emplace_back(false_expr);
  res = args_replacer.InitWithEqCons(eq_exprs);
  EXPECT_TRUE(res);
  EXPECT_TRUE(args_replacer.expr_factors_map_.empty());
  EXPECT_TRUE(args_replacer.factor_expr_map_.empty());
  eq_exprs.clear();
  args_replacer.Reset();
  Expr true_expr = Div(stepm, basem);
  eq_exprs[g_father_to_child_no_tail].emplace_back(true_expr);
  res = args_replacer.InitWithEqCons(eq_exprs);
  EXPECT_TRUE(res);
  EXPECT_TRUE(args_replacer.expr_factors_map_.size() == 1u);
  EXPECT_TRUE(args_replacer.expr_factors_map_.size() == args_replacer.factor_expr_map_.size());
}

TEST_F(ArgsReplaceUtest, test_get_leaf_exprs_success_1)
{
  ExprInfoMap expr_info_map;
  Expr basem = Var("basem");
  Expr stepm = Var("stepm");
  Expr tilem = Var("tilem");
  expr_info_map.emplace(basem, StubVarInfo(16u, stepm, true));
  expr_info_map.emplace(stepm, StubVarInfo(16u, tilem, true));
  ArgsReplacer args_replacer(expr_info_map);
  args_replacer.expr_factors_map_[stepm].emplace_back(basem);
  args_replacer.factor_expr_map_[basem] = stepm;
  args_replacer.GetLeafExprs();
  EXPECT_TRUE(args_replacer.new_expr_ori_expr_map_.size() == 1u);
  EXPECT_TRUE(args_replacer.ori_expr_new_expr_map_.size() == 1u);
  EXPECT_TRUE(args_replacer.replaced_expr_queue_.size() == 1);
  args_replacer.replaced_expr_queue_.front()->Eq(basem);
  EXPECT_TRUE(args_replacer.ori_expr_new_expr_map_.find(basem) !=
              args_replacer.ori_expr_new_expr_map_.end());
  dumps(args_replacer.ori_expr_new_expr_map_[basem]->Str());
  EXPECT_TRUE(args_replacer.new_expr_ori_expr_map_.find(Var("basem_base")) !=
              args_replacer.new_expr_ori_expr_map_.end());
}

TEST_F(ArgsReplaceUtest, test_get_leaf_exprs_failed_1)
{
  ExprInfoMap expr_info_map;
  Expr basem = Var("basem");
  Expr stepm = Var("stepm");
  Expr tilem = Var("tilem");
  expr_info_map.emplace(basem, StubVarInfo(10u, stepm, true));
  expr_info_map.emplace(stepm, StubVarInfo(16u, tilem, true));
  ArgsReplacer args_replacer(expr_info_map);
  args_replacer.expr_factors_map_[stepm].emplace_back(basem);
  args_replacer.factor_expr_map_[basem] = stepm;
  auto res = args_replacer.GetLeafExprs();
  EXPECT_FALSE(res);
}

TEST_F(ArgsReplaceUtest, test_get_leaf_exprs_success_2)
{
  ExprInfoMap expr_info_map;
  Expr basem = Var("basem");
  Expr stepm = Var("stepm");
  Expr tilem = Var("tilem");
  expr_info_map.emplace(basem, StubVarInfo(1u, stepm, true));
  expr_info_map.emplace(stepm, StubVarInfo(16u, tilem, true));
  ArgsReplacer args_replacer(expr_info_map);
  args_replacer.expr_factors_map_[stepm].emplace_back(basem);
  args_replacer.factor_expr_map_[basem] = stepm;
  auto res = args_replacer.GetLeafExprs();
  EXPECT_TRUE(res);
  EXPECT_TRUE(args_replacer.new_expr_ori_expr_map_.size() == 1);
  EXPECT_TRUE(args_replacer.ori_expr_new_expr_map_.size() == 1);
  EXPECT_TRUE(args_replacer.new_expr_ori_expr_map_.find(basem) !=
              args_replacer.new_expr_ori_expr_map_.end());
  EXPECT_TRUE(args_replacer.new_expr_ori_expr_map_[basem] == basem);
}

TEST_F(ArgsReplaceUtest, test_get_leaf_exprs_success_3)
{
  ExprInfoMap expr_info_map;
  Expr basem = Var("basem");
  Expr stepm = Var("stepm");
  Expr tilem = Var("tilem");
  expr_info_map.emplace(basem, StubVarInfo(16u, stepm, false));
  expr_info_map.emplace(stepm, StubVarInfo(16u, tilem, true));
  ArgsReplacer args_replacer(expr_info_map);
  args_replacer.expr_factors_map_[stepm].emplace_back(basem);
  args_replacer.factor_expr_map_[basem] = stepm;
  auto res = args_replacer.GetLeafExprs();
  EXPECT_TRUE(res);
  EXPECT_TRUE(args_replacer.new_expr_ori_expr_map_.size() == 1);
  EXPECT_TRUE(args_replacer.ori_expr_new_expr_map_.size() == 1);
  EXPECT_TRUE(args_replacer.new_expr_ori_expr_map_.find(basem) !=
              args_replacer.new_expr_ori_expr_map_.end());
  EXPECT_TRUE(args_replacer.new_expr_ori_expr_map_[basem] == basem);
}

TEST_F(ArgsReplaceUtest, test_get_leaf_exprs_failed_2)
{
  ExprInfoMap expr_info_map;
  Expr basem = Var("basem");
  Expr stepm = Var("stepm");
  Expr tilem = Var("tilem");
  expr_info_map.emplace(basem, StubVarInfo(16u, stepm, true));
  expr_info_map.emplace(stepm, StubVarInfo(16u, tilem, true));
  ArgsReplacer args_replacer(expr_info_map);
  args_replacer.expr_factors_map_[stepm].emplace_back(basem);
  args_replacer.factor_expr_map_[basem] = stepm;
  args_replacer.ori_expr_new_expr_map_[basem] = stepm;
  auto res = args_replacer.GetLeafExprs();
  EXPECT_FALSE(res);
}

TEST_F(ArgsReplaceUtest, test_get_leaf_exprs_failed_3)
{
  ExprInfoMap expr_info_map;
  Expr basem = Var("basem");
  Expr stepm = Var("stepm");
  Expr tilem = Var("tilem");
  ArgsReplacer args_replacer(expr_info_map);
  args_replacer.expr_factors_map_[stepm].emplace_back(basem);
  args_replacer.factor_expr_map_[basem] = stepm;
  auto res = args_replacer.GetLeafExprs();
  EXPECT_FALSE(res);
}

TEST_F(ArgsReplaceUtest, test_align_replace)
{
  ExprInfoMap expr_info_map;
  Expr basem = Var("basem");
  Expr stepm = Var("stepm");
  Expr tilem = Var("tilem");
  expr_info_map.emplace(basem, StubVarInfo(1u, stepm, true));
  expr_info_map.emplace(stepm, StubVarInfo(16u, tilem, true));
  ArgsReplacer args_replacer(expr_info_map);
  args_replacer.GetAlignReplacedVars(basem);
  args_replacer.GetAlignReplacedVars(stepm);
  EXPECT_TRUE(args_replacer.ori_expr_new_expr_map_.size() == 2);
  EXPECT_TRUE(args_replacer.ori_expr_new_expr_map_[basem]->Eq(basem));
  dumps(args_replacer.ori_expr_new_expr_map_[basem]->Str());
  EXPECT_FALSE(args_replacer.ori_expr_new_expr_map_[stepm]->Eq(stepm));
  dumps(args_replacer.ori_expr_new_expr_map_[stepm]->Str());
}

TEST_F(ArgsReplaceUtest, test_factor_replace_1)
{
  ExprInfoMap expr_info_map;
  Expr basem = Var("basem");
  Expr stepm = Var("stepm");
  Expr tilem = Var("tilem");
  expr_info_map.emplace(basem, StubVarInfo(1u, stepm, true));
  expr_info_map.emplace(stepm, StubVarInfo(16u, tilem, true));
  ArgsReplacer args_replacer(expr_info_map);
  args_replacer.expr_factors_map_[stepm].emplace_back(basem);
  args_replacer.factor_expr_map_[basem] = stepm;
  args_replacer.ori_expr_new_expr_map_[basem] = basem;
  args_replacer.GetFactorReplacedVars(stepm);
  EXPECT_TRUE(args_replacer.ori_expr_new_expr_map_.find(stepm) !=
              args_replacer.ori_expr_new_expr_map_.end());
  Expr root_replaces_vars = args_replacer.ori_expr_new_expr_map_[stepm];
  dumps(root_replaces_vars->Str());
  args_replacer.ori_expr_new_expr_map_.clear();
  args_replacer.expr_factors_map_[tilem].emplace_back(stepm);
  args_replacer.factor_expr_map_[stepm] = tilem;
  args_replacer.ori_expr_new_expr_map_[basem] = basem;
  args_replacer.GetFactorReplacedVars(stepm);
  EXPECT_TRUE(args_replacer.ori_expr_new_expr_map_.find(stepm) !=
              args_replacer.ori_expr_new_expr_map_.end());
  Expr no_root_replaces_vars = args_replacer.ori_expr_new_expr_map_[stepm];
  dumps(no_root_replaces_vars->Str());
  EXPECT_FALSE(root_replaces_vars->Eq(no_root_replaces_vars));
}

TEST_F(ArgsReplaceUtest, test_replace_parent_exprs)
{
  ExprInfoMap expr_info_map;
  Expr basem = Var("basem");
  Expr stepm = Var("stepm");
  Expr tilem = Var("tilem");
  expr_info_map.emplace(basem, StubVarInfo(1u, stepm, true));
  expr_info_map.emplace(stepm, StubVarInfo(256u, tilem, true));
  expr_info_map.emplace(tilem, StubVarInfo(16u, nullptr, true));
  ArgsReplacer args_replacer(expr_info_map);
  args_replacer.expr_factors_map_[stepm].emplace_back(basem);
  args_replacer.factor_expr_map_[basem] = stepm;
  args_replacer.expr_factors_map_[tilem].emplace_back(stepm);
  args_replacer.factor_expr_map_[stepm] = tilem;
  args_replacer.GetSelfReplacedVars(basem);
  auto res = args_replacer.ReplaceParentExprs();
  EXPECT_TRUE(res);
  EXPECT_EQ(args_replacer.ori_expr_new_expr_map_.size(), 3);
  EXPECT_TRUE(args_replacer.ori_expr_new_expr_map_[basem]->Eq(basem));
  dumps(args_replacer.ori_expr_new_expr_map_[stepm]->Str());
  EXPECT_TRUE(args_replacer.new_expr_ori_expr_map_.find(Var("stepm_base"))
              != args_replacer.new_expr_ori_expr_map_.end());
  EXPECT_TRUE(args_replacer.new_expr_ori_expr_map_.find(Var("tilem_div_align"))
              != args_replacer.ori_expr_new_expr_map_.end());
  dumps(args_replacer.ori_expr_new_expr_map_[tilem]->Str());
}

TEST_F(ArgsReplaceUtest, test_replace_parent_exprs_2)
{
  ExprInfoMap expr_info_map;
  Expr basem = Var("basem");
  Expr stepm = Var("stepm");
  Expr tilem = Var("tilem");
  expr_info_map.emplace(basem, StubVarInfo(1u, stepm, true));
  expr_info_map.emplace(stepm, StubVarInfo(256u, tilem, true));
  expr_info_map.emplace(tilem, StubVarInfo(16u, nullptr, false));
  ArgsReplacer args_replacer(expr_info_map);
  args_replacer.expr_factors_map_[stepm].emplace_back(basem);
  args_replacer.factor_expr_map_[basem] = stepm;
  args_replacer.expr_factors_map_[tilem].emplace_back(stepm);
  args_replacer.factor_expr_map_[stepm] = tilem;
  args_replacer.GetSelfReplacedVars(basem);
  auto res = args_replacer.ReplaceParentExprs();
  EXPECT_TRUE(res);
  EXPECT_EQ(args_replacer.ori_expr_new_expr_map_.size(), 3);
  EXPECT_TRUE(args_replacer.ori_expr_new_expr_map_[basem]->Eq(basem));
  dumps(args_replacer.ori_expr_new_expr_map_[stepm]->Str());
  EXPECT_TRUE(args_replacer.new_expr_ori_expr_map_.find(Var("stepm_base"))
              != args_replacer.new_expr_ori_expr_map_.end());
  EXPECT_TRUE(args_replacer.new_expr_ori_expr_map_.find(tilem)
              != args_replacer.ori_expr_new_expr_map_.end());
  EXPECT_TRUE(args_replacer.new_expr_ori_expr_map_[tilem]->Eq(tilem));
}

TEST_F(ArgsReplaceUtest, test_replace_naive_exprs)
{
  ExprInfoMap expr_info_map;
  Expr basem = Var("basem");
  Expr stepm = Var("stepm");
  Expr tilem = Var("tilem");
  expr_info_map.emplace(basem, StubVarInfo(1u, stepm, true));
  expr_info_map.emplace(stepm, StubVarInfo(256u, tilem, true));
  expr_info_map.emplace(tilem, StubVarInfo(16u, nullptr, false));
  ArgsReplacer args_replacer(expr_info_map);
  args_replacer.ReplaceNaiveExpr();
  EXPECT_TRUE(args_replacer.ori_expr_new_expr_map_[basem]->Eq(basem));
  EXPECT_TRUE(args_replacer.ori_expr_new_expr_map_[tilem]->Eq(tilem));
}

TEST_F(ArgsReplaceUtest, test_get_result)
{
  ExprInfoMap expr_info_map;
  Expr basem = Var("basem");
  Expr stepm = Var("stepm");
  Expr tilem = Var("tilem");
  expr_info_map.emplace(basem, StubVarInfo(1u, stepm, true));
  expr_info_map.emplace(stepm, StubVarInfo(256u, tilem, true));
  expr_info_map.emplace(tilem, StubVarInfo(16u, nullptr, false));
  ArgsReplacer args_replacer(expr_info_map);
  args_replacer.ReplaceNaiveExpr();
  ExprExprMap replaced_vars;
  ExprExprMap replacements;
  ExprExprMap new_expr_replacements;
  args_replacer.GetReplaceResult(replaced_vars, replacements, new_expr_replacements);
  EXPECT_EQ(replacements.size(), 1u);
  EXPECT_EQ(new_expr_replacements.size(), 1u);
  EXPECT_TRUE(replacements.find(stepm) != replacements.end());
}


TEST_F(ArgsReplaceUtest, test_do_replace)
{
  ExprInfoMap expr_info_map;
  Expr basem = Var("basem");
  Expr stepm = Var("stepm");
  Expr tilem = Var("tilem");
  expr_info_map.emplace(basem, StubVarInfo(1u, stepm, true));
  expr_info_map.emplace(stepm, StubVarInfo(256u, tilem, true));
  expr_info_map.emplace(tilem, StubVarInfo(16u, nullptr, false));
  ArgsReplacer args_replacer(expr_info_map);
  Expr true_expr = Div(stepm, basem);
  std::map<std::string, std::vector<Expr>> eq_exprs;
  eq_exprs[g_father_to_child_no_tail].emplace_back(true_expr);
  auto res = args_replacer.DoReplace(eq_exprs);
  EXPECT_TRUE(res);
  ExprExprMap replaced_vars;
  ExprExprMap replacements;
  ExprExprMap new_expr_replacements;
  args_replacer.GetReplaceResult(replaced_vars, replacements, new_expr_replacements);
  EXPECT_EQ(replacements.size(), 1u);
  EXPECT_EQ(new_expr_replacements.size(), 1u);
  EXPECT_TRUE(replacements.find(stepm) != replacements.end());
}
