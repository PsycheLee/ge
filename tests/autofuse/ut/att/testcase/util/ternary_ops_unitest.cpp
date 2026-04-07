/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <gtest/gtest.h>
#include "util/perf_expr_semantic.h"
#include "util/ternary_op.h"

namespace att {

class TernaryOpsUtilsUnitTest : public testing::Test {
 public:
  void SetUp() override {}
  void TearDown() override {}

  void SetupCommonTernaryOps(std::map<Expr, TernaryOp, ExprCmp> &ternary_ops,
                             Expr &res1, Expr &res2, Expr &res3,
                             Expr &expr1, Expr &expr2, Expr &expr3,
                             Expr &expr4, Expr &expr5) const {
    res1 = CreateExpr("res1");
    res2 = CreateExpr("res2");
    res3 = CreateExpr("res3");
    expr1 = CreateExpr("expr1");
    expr2 = CreateExpr("expr2");
    expr3 = CreateExpr("expr3");
    expr4 = CreateExpr("expr4");
    expr5 = CreateExpr("expr5");
    TernaryOp ternary_op1 = TernaryOp(res3 + res2);
    ternary_op1.SetVariable(res1);
    ternary_ops[res1] = ternary_op1;
    TernaryOp ternary_op2 = TernaryOp(CondType::K_EQ, expr2, res3, expr4, expr3);
    ternary_op2.SetVariable(res2);
    ternary_ops[res2] = ternary_op2;
    TernaryOp ternary_op3 = TernaryOp(CondType::K_LE, expr4, expr5, expr1, expr3);
    ternary_op3.SetVariable(res3);
    ternary_ops[res3] = ternary_op3;
  }
};

TEST_F(TernaryOpsUtilsUnitTest, TestConcursiveReplaceVars) {
  std::map<Expr, TernaryOp, ExprCmp> ternary_ops;
  Expr res1 = CreateExpr("res1");
  Expr res2 = CreateExpr("res2");
  Expr res3 = CreateExpr("res3");
  Expr expr1 = CreateExpr("expr1");
  Expr expr2 = CreateExpr("expr2");
  Expr expr3 = CreateExpr("expr3");
  TernaryOp ternary_op1 = TernaryOp(expr1 + res2);
  ternary_op1.SetVariable(res1);
  ternary_ops[res1] = ternary_op1;
  TernaryOp ternary_op2 = TernaryOp(CondType::K_EQ, expr2, CreateExpr(2), res3, expr3);
  ternary_op2.SetVariable(res2);
  ternary_ops[res2] = ternary_op2;
  TernaryOp ternary_op3 = TernaryOp(CreateExpr(3));
  ternary_op3.SetVariable(res3);
  ternary_ops[res3] = ternary_op3;
  auto res = ConcursiveReplaceVars(ternary_ops);
  EXPECT_TRUE(!res.empty());
  EXPECT_EQ(Str(res1.Replace(res)), "(TernaryOp(IsEqual(expr2, 2), 3, expr3) + expr1)");
  EXPECT_EQ(Str(res2.Replace(res)), "TernaryOp(IsEqual(expr2, 2), 3, expr3)");
  EXPECT_EQ(Str(res3.Replace(res)), "3");
}

TEST_F(TernaryOpsUtilsUnitTest, TestConcursiveReplaceVars2) {
  std::map<Expr, TernaryOp, ExprCmp> ternary_ops;
  Expr res1, res2, res3, expr1, expr2, expr3, expr4, expr5;
  SetupCommonTernaryOps(ternary_ops, res1, res2, res3, expr1, expr2, expr3, expr4, expr5);
  Expr res4 = CreateExpr("res4");
  TernaryOp ternary_op4 = TernaryOp(CondType::K_GE, expr4, expr5, expr1, expr3);
  ternary_op4.SetVariable(res4);
  ternary_ops[res4] = ternary_op4;
  auto res = ConcursiveReplaceVars(ternary_ops);
  EXPECT_TRUE(!res.empty());
  EXPECT_EQ(Str(res1.Replace(res)), "(TernaryOp(IsEqual(expr2, TernaryOp(expr4 <= expr5, expr1, expr3)), expr4, expr3) + TernaryOp(expr4 <= expr5, expr1, expr3))");
  EXPECT_EQ(Str(res2.Replace(res)), "TernaryOp(IsEqual(expr2, TernaryOp(expr4 <= expr5, expr1, expr3)), expr4, expr3)");
  EXPECT_EQ(Str(res3.Replace(res)), "TernaryOp(expr4 <= expr5, expr1, expr3)");
  EXPECT_EQ(Str(res4.Replace(res)), "TernaryOp(expr4 >= expr5, expr1, expr3)");
}

TEST_F(TernaryOpsUtilsUnitTest, TestConcursiveRelatedVars) {
  std::map<Expr, TernaryOp, ExprCmp> ternary_ops;
  Expr res1, res2, res3, expr1, expr2, expr3, expr4, expr5;
  SetupCommonTernaryOps(ternary_ops, res1, res2, res3, expr1, expr2, expr3, expr4, expr5);
  auto res = ConcursiveRelatedVars(ternary_ops);
  EXPECT_TRUE(!res.empty());
  EXPECT_EQ(GetVecString(res[res1]), "expr4,expr5,expr1,expr3,expr2,expr4,expr5,expr1,expr3,expr4,expr3,");
  EXPECT_EQ(GetVecString(res[res2]), "expr2,expr4,expr5,expr1,expr3,expr4,expr3,");
  EXPECT_EQ(GetVecString(res[res3]), "expr4,expr5,expr1,expr3,");
}

TEST_F(TernaryOpsUtilsUnitTest, TestUpdateReplaceVars) {
  std::map<Expr, TernaryOp, ExprCmp> ternary_ops;
  Expr rec = CreateExpr("rec");
  Expr res1 = CreateExpr("res1");
  Expr expr1 = CreateExpr("expr1");
  TernaryOp ternary_op1 = TernaryOp(expr1 + res1);
  std::vector<std::pair<Expr, Expr>> expr_map;
  expr_map.emplace_back(std::make_pair(res1, rec));
  ternary_op1.SetVariable(res1);
  ternary_ops[res1] = ternary_op1;
  ternary_ops[res1].UpdateRelatedVars(expr_map);
  auto related_maps = ternary_ops[res1].GetRelatedVars();
  EXPECT_TRUE(find(related_maps.begin(), related_maps.end(), rec) != related_maps.end());
}

TEST_F(TernaryOpsUtilsUnitTest, TestBuildConditionSemanticNameUsesLabelFirst) {
  const std::string cond_name = BuildConditionSemanticName("small_load", CondType::K_LT,
                                                           CreateExpr("expr1"), CreateExpr(512));
  EXPECT_EQ(cond_name, "is_small_load");
  EXPECT_NE(cond_name, "cond");
  EXPECT_NE(cond_name, "expr1");
}

TEST_F(TernaryOpsUtilsUnitTest, TestBuildBranchSemanticNamesUseKnownLabels) {
  const auto small_load_names = BuildBranchSemanticNames("small_load", CondType::K_LT,
                                                         CreateExpr("expr1"), CreateExpr(512));
  EXPECT_EQ(small_load_names.true_branch_name, "small_load_perf");
  EXPECT_EQ(small_load_names.false_branch_name, "normal_load_perf");

  const auto aligned_names = BuildBranchSemanticNames("vec_aligned", CondType::K_EQ,
                                                      CreateExpr("expr1"), CreateExpr(1));
  EXPECT_EQ(aligned_names.true_branch_name, "aligned_perf");
  EXPECT_EQ(aligned_names.false_branch_name, "unaligned_perf");

  const auto swap_names = BuildBranchSemanticNames("need_swap", CondType::K_EQ,
                                                   CreateExpr("expr1"), CreateExpr(1));
  EXPECT_EQ(swap_names.true_branch_name, "swap_perf");
  EXPECT_EQ(swap_names.false_branch_name, "no_swap_perf");
  EXPECT_NE(aligned_names.true_branch_name, "true_branch_perf");
  EXPECT_NE(aligned_names.false_branch_name, "false_branch_perf");
}

TEST_F(TernaryOpsUtilsUnitTest, TestFallbackSemanticNamingSanitizeTruncateAndConflict) {
  const std::string cond_name = BuildConditionSemanticName("", CondType::K_EQ,
                                                           CreateExpr("Expr-1"), CreateExpr("512 Bytes"), 18U);
  EXPECT_EQ(cond_name, "is_eq_expr_1_512");
  EXPECT_NE(cond_name, "cond");
  EXPECT_NE(cond_name, "expr1");

  const auto branch_names = BuildBranchSemanticNames("Bad Label###Name", CondType::K_EQ,
                                                     CreateExpr("Expr-1"), CreateExpr("512 Bytes"), 18U);
  EXPECT_EQ(branch_names.true_branch_name, "bad_label_name_tru");
  EXPECT_EQ(branch_names.false_branch_name, "non_bad_label_nam");
  EXPECT_NE(branch_names.true_branch_name, "true_branch_perf");
  EXPECT_NE(branch_names.false_branch_name, "false_branch_perf");

  ScopeNamer namer(12U);
  EXPECT_EQ(namer.Allocate("Bad Label###Name"), "bad_label_na");
  EXPECT_EQ(namer.Allocate("Bad Label###Name"), "bad_label_1");
  EXPECT_EQ(namer.Allocate("Bad Label###Name"), "bad_label_2");
}

TEST_F(TernaryOpsUtilsUnitTest, TestTryBreakdownPerfExprMatchLoadStoreFunc) {
  const Expr expr = CreateExpr("((((x * y) * 2) / (7 + (3 / block_dim))) + 27) + (0 * (256 - (27 + (512 / (7 + (3 / block_dim))))))");
  const auto breakdown = TryBreakdownPerfExpr(expr, "normal_load_perf");

  ASSERT_TRUE(breakdown.matched);
  EXPECT_EQ(breakdown.branch_semantic, "normal_load_perf");
  EXPECT_EQ(breakdown.items.size(), 6U);
  EXPECT_EQ(breakdown.items[0].semantic_name, "dim_product");
  EXPECT_EQ(breakdown.items[0].value_type, SemanticExprValueType::kInt64);
  EXPECT_EQ(Str(breakdown.items[0].expr), "(x * y)");
  EXPECT_EQ(breakdown.items[1].semantic_name, "data_size");
  EXPECT_EQ(breakdown.items[1].value_type, SemanticExprValueType::kInt64);
  EXPECT_EQ(Str(breakdown.items[1].expr), "((x * y) * 2)");
  EXPECT_EQ(breakdown.items[2].semantic_name, "throughput");
  EXPECT_EQ(Str(breakdown.items[2].expr), "(7 + (3 / block_dim))");
  EXPECT_EQ(breakdown.items[3].semantic_name, "cycles");
  EXPECT_EQ(Str(breakdown.items[3].expr), "(((x * y) * 2) / (7 + (3 / block_dim)))");
  EXPECT_EQ(breakdown.items[4].semantic_name, "head_cost");
  EXPECT_EQ(Str(breakdown.items[4].expr), "27");
  EXPECT_EQ(breakdown.items[5].semantic_name, "penalty");
  EXPECT_EQ(Str(breakdown.items[5].expr), "(0 * (256 - (27 + (512 / (7 + (3 / block_dim))))))");
  EXPECT_EQ(Str(breakdown.final_expr), "(cycles + head_cost + penalty)");
}

TEST_F(TernaryOpsUtilsUnitTest, TestTryBreakdownPerfExprMatchLoadUbStride) {
  const Expr expr = CreateExpr("(((((((x * y) * 2) / (y * 2)) * 32) / (7 + (3 / block_dim))) + 27) + (1 * (256 - (27 + (512 / (7 + (3 / block_dim)))))))");
  const auto breakdown = TryBreakdownPerfExpr(expr, "small_load_perf");

  ASSERT_TRUE(breakdown.matched);
  EXPECT_EQ(breakdown.branch_semantic, "small_load_perf");
  EXPECT_EQ(breakdown.items.size(), 7U);
  EXPECT_EQ(breakdown.items[0].semantic_name, "dim_product");
  EXPECT_EQ(Str(breakdown.items[0].expr), "(x * y)");
  EXPECT_EQ(breakdown.items[1].semantic_name, "block_len");
  EXPECT_EQ(breakdown.items[1].value_type, SemanticExprValueType::kInt64);
  EXPECT_EQ(Str(breakdown.items[1].expr), "(y * 2)");
  EXPECT_EQ(breakdown.items[2].semantic_name, "data_size");
  EXPECT_EQ(Str(breakdown.items[2].expr), "((((x * y) * 2) / (y * 2)) * 32)");
  EXPECT_EQ(breakdown.items[3].semantic_name, "throughput");
  EXPECT_EQ(Str(breakdown.items[3].expr), "(7 + (3 / block_dim))");
  EXPECT_EQ(breakdown.items[4].semantic_name, "cycles");
  EXPECT_EQ(Str(breakdown.items[4].expr), "(((((x * y) * 2) / (y * 2)) * 32) / (7 + (3 / block_dim)))");
  EXPECT_EQ(breakdown.items[5].semantic_name, "head_cost");
  EXPECT_EQ(Str(breakdown.items[5].expr), "27");
  EXPECT_EQ(breakdown.items[6].semantic_name, "penalty");
  EXPECT_EQ(Str(breakdown.items[6].expr), "(1 * (256 - (27 + (512 / (7 + (3 / block_dim))))))");
}

TEST_F(TernaryOpsUtilsUnitTest, TestTryBreakdownPerfExprStrideV2Matched) {
  const Expr expr = CreateExpr("(2 * (x * y) * Min((stride * 2), 64))");
  const auto breakdown = TryBreakdownPerfExpr(expr, "stride_perf");

  ASSERT_TRUE(breakdown.matched);
  EXPECT_EQ(breakdown.branch_semantic, "stride_perf");
  EXPECT_EQ(breakdown.items.size(), 2U);
  EXPECT_EQ(breakdown.items[0].semantic_name, "block_count");
  EXPECT_EQ(Str(breakdown.items[0].expr), "(x * y)");
  EXPECT_EQ(breakdown.items[1].semantic_name, "stride_used");
  EXPECT_EQ(Str(breakdown.items[1].expr), "Min((stride * 2), 64)");
  EXPECT_EQ(Str(breakdown.final_expr), "((2 * block_count) * stride_used)");
}

TEST_F(TernaryOpsUtilsUnitTest, TestTryBreakdownPerfExprStrideV2WithPenaltyMatched) {
  const Expr expr = CreateExpr("((2 * (x * y) * Min((stride * 2), 64)) + (3 * (x * y) * Min((stride * 2), 64)))");
  const auto breakdown = TryBreakdownPerfExpr(expr, "stride_penalty_perf");

  ASSERT_TRUE(breakdown.matched);
  EXPECT_EQ(breakdown.branch_semantic, "stride_penalty_perf");
  EXPECT_EQ(breakdown.items.size(), 3U);
  EXPECT_EQ(breakdown.items[0].semantic_name, "block_count");
  EXPECT_EQ(Str(breakdown.items[0].expr), "(x * y)");
  EXPECT_EQ(breakdown.items[1].semantic_name, "stride_used");
  EXPECT_EQ(Str(breakdown.items[1].expr), "Min((stride * 2), 64)");
  EXPECT_EQ(breakdown.items[2].semantic_name, "penalty");
  EXPECT_EQ(Str(breakdown.items[2].expr), "(3 * (x * y) * Min((stride * 2), 64))");
  EXPECT_EQ(Str(breakdown.final_expr), "(((2 * block_count) * stride_used) + penalty)");
}

TEST_F(TernaryOpsUtilsUnitTest, TestTryBreakdownPerfExprLinearMatched) {
  const Expr expr = CreateExpr("((1.5 * (x * y)) + 7)");
  const auto breakdown = TryBreakdownPerfExpr(expr, "linear_perf");

  ASSERT_TRUE(breakdown.matched);
  EXPECT_EQ(breakdown.branch_semantic, "linear_perf");
  EXPECT_EQ(breakdown.items.size(), 2U);
  EXPECT_EQ(breakdown.items[0].semantic_name, "dim_product");
  EXPECT_EQ(Str(breakdown.items[0].expr), "(x * y)");
  EXPECT_EQ(breakdown.items[1].semantic_name, "base_cost");
  EXPECT_EQ(Str(breakdown.items[1].expr), "7");
  EXPECT_EQ(Str(breakdown.final_expr), "((1.5 * dim_product) + base_cost)");
}

TEST_F(TernaryOpsUtilsUnitTest, TestTryBreakdownPerfExprStrideNoMatchFallback) {
  const Expr expr = CreateExpr("(2 * (x + y) * (stride * 2))");
  const auto breakdown = TryBreakdownPerfExpr(expr, "stride_perf");

  EXPECT_FALSE(breakdown.matched);
  EXPECT_TRUE(breakdown.items.empty());
  EXPECT_EQ(breakdown.branch_semantic, "stride_perf");
  EXPECT_EQ(Str(breakdown.final_expr), "((2 * (x + y)) * (stride * 2))");
}


TEST_F(TernaryOpsUtilsUnitTest, TestTryBreakdownPerfExprLinearNoMatchFallback) {
  const Expr expr = CreateExpr("((x * y) + 7)");
  const auto breakdown = TryBreakdownPerfExpr(expr, "linear_perf");

  EXPECT_FALSE(breakdown.matched);
  EXPECT_TRUE(breakdown.items.empty());
  EXPECT_EQ(breakdown.branch_semantic, "linear_perf");
  EXPECT_EQ(Str(breakdown.final_expr), "((x * y) + 7)");
}

TEST_F(TernaryOpsUtilsUnitTest, TestStructuredPerfDeclUsesSemanticBreakdownForStridePath) {
  TernaryOp ternary_op(CondType::K_LT, CreateExpr("stride_size"), CreateExpr(512),
                       CreateExpr("(2 * (x * y) * Min((stride * 2), 64))"),
                       CreateExpr("(foo + bar)"));
  ternary_op.SetVariable(CreateExpr("branch_perf"));
  ternary_op.SetCondLabel("small_load");

  const StructuredPerfDecl decl = ternary_op.BuildStructuredPerfDecl("branch_perf");
  const auto &result_decl = std::get<PerfDeclStmt>(decl.block.stmts[0]);
  const auto &block_count = std::get<PerfDeclStmt>(decl.block.stmts[2]);
  const auto &stride_used = std::get<PerfDeclStmt>(decl.block.stmts[3]);
  const auto &inline_branch = std::get<PerfInlineBranchExpr>(decl.block.stmts[4]);
  EXPECT_EQ(result_decl.var_name, "branch_perf");
  EXPECT_FALSE(result_decl.has_init);
  EXPECT_EQ(block_count.var_name, "block_count");
  EXPECT_EQ(Str(block_count.init_expr.expr), "(x * y)");
  EXPECT_EQ(stride_used.var_name, "stride_used");
  EXPECT_EQ(Str(stride_used.init_expr.expr), "Min((stride * 2), 64)");
  EXPECT_EQ(inline_branch.var_name, "branch_perf");
  EXPECT_EQ(inline_branch.cond_name, "is_small_load");
  EXPECT_EQ(Str(inline_branch.true_expr.expr), "((2 * block_count) * stride_used)");
  EXPECT_EQ(Str(inline_branch.false_expr.expr), "normal_load_perf");
}

TEST_F(TernaryOpsUtilsUnitTest, TestStructuredPerfCanonicalKeyDedupsDifferentLocalSuffixes) {
  StructuredPerfDecl lhs;
  lhs.result_var_name = "branch_perf";
  lhs.result_type = PerfValueType::kDouble;
  lhs.block.stmts.emplace_back(PerfDeclStmt{"is_small_load", PerfValueType::kBool, {CreateExpr("load_size < 512")}, true});
  lhs.block.stmts.emplace_back(PerfDeclStmt{"dim_product", PerfValueType::kInt64, {CreateExpr("x * y")}, true});
  lhs.block.stmts.emplace_back(PerfAssignStmt{"branch_perf", {CreateExpr("TernaryOp(is_small_load, dim_product + foo, bar)")}});

  StructuredPerfDecl rhs;
  rhs.result_var_name = "branch_perf_1";
  rhs.result_type = PerfValueType::kDouble;
  rhs.block.stmts.emplace_back(PerfDeclStmt{"is_small_load_1", PerfValueType::kBool, {CreateExpr("load_size < 512")}, true});
  rhs.block.stmts.emplace_back(PerfDeclStmt{"dim_product_1", PerfValueType::kInt64, {CreateExpr("y * x")}, true});
  rhs.block.stmts.emplace_back(PerfAssignStmt{"branch_perf_1", {CreateExpr("TernaryOp(is_small_load_1, foo + dim_product_1, bar)")}});

  EXPECT_EQ(BuildStructuredPerfCanonicalKey(lhs), BuildStructuredPerfCanonicalKey(rhs));
}

TEST_F(TernaryOpsUtilsUnitTest, TestStructuredPerfCanonicalKeyKeepsCondSemanticLabel) {
  StructuredPerfDecl lhs;
  lhs.result_var_name = "branch_perf";
  lhs.result_type = PerfValueType::kDouble;
  lhs.block.stmts.emplace_back(PerfDeclStmt{"is_small_load", PerfValueType::kBool, {CreateExpr("load_size < 512")}, true});
  lhs.block.stmts.emplace_back(PerfAssignStmt{"branch_perf", {CreateExpr("TernaryOp(is_small_load, foo, bar)")}});

  StructuredPerfDecl rhs;
  rhs.result_var_name = "branch_perf_1";
  rhs.result_type = PerfValueType::kDouble;
  rhs.block.stmts.emplace_back(PerfDeclStmt{"is_aligned_32b", PerfValueType::kBool, {CreateExpr("load_size < 512")}, true});
  rhs.block.stmts.emplace_back(PerfAssignStmt{"branch_perf_1", {CreateExpr("TernaryOp(is_aligned_32b, foo, bar)")}});

  EXPECT_NE(BuildStructuredPerfCanonicalKey(lhs), BuildStructuredPerfCanonicalKey(rhs));
}

TEST_F(TernaryOpsUtilsUnitTest, TestStructuredPerfCanonicalKeyDistinguishesNestedBlocks) {
  StructuredPerfDecl lhs;
  lhs.result_var_name = "branch_perf";
  lhs.result_type = PerfValueType::kDouble;
  lhs.block.stmts.emplace_back(PerfDeclStmt{"is_small_load", PerfValueType::kBool, {CreateExpr("load_size < 512")}, true});
  auto lhs_if = std::make_shared<PerfIfStmt>();
  lhs_if->cond_name = "is_small_load";
  lhs_if->cond_expr = {CreateExpr("load_size < 512")};
  lhs_if->true_block = std::make_shared<PerfBlock>();
  lhs_if->false_block = std::make_shared<PerfBlock>();
  lhs_if->true_block->stmts.emplace_back(PerfDeclStmt{"dim_product", PerfValueType::kInt64, {CreateExpr("x * y")}, true});
  lhs_if->false_block->stmts.emplace_back(PerfDeclStmt{"base_cost", PerfValueType::kDouble, {CreateExpr("7")}, true});
  lhs.block.stmts.emplace_back(lhs_if);
  lhs.block.stmts.emplace_back(PerfAssignStmt{"branch_perf", {CreateExpr("TernaryOp(is_small_load, dim_product, base_cost)")}});

  StructuredPerfDecl rhs;
  rhs.result_var_name = "branch_perf";
  rhs.result_type = PerfValueType::kDouble;
  rhs.block.stmts.emplace_back(PerfDeclStmt{"is_small_load", PerfValueType::kBool, {CreateExpr("load_size < 512")}, true});
  auto rhs_if = std::make_shared<PerfIfStmt>();
  rhs_if->cond_name = "is_small_load";
  rhs_if->cond_expr = {CreateExpr("load_size < 512")};
  rhs_if->true_block = std::make_shared<PerfBlock>();
  rhs_if->false_block = std::make_shared<PerfBlock>();
  rhs_if->true_block->stmts.emplace_back(PerfDeclStmt{"base_cost", PerfValueType::kDouble, {CreateExpr("7")}, true});
  rhs_if->false_block->stmts.emplace_back(PerfDeclStmt{"dim_product", PerfValueType::kInt64, {CreateExpr("x * y")}, true});
  rhs.block.stmts.emplace_back(rhs_if);
  rhs.block.stmts.emplace_back(PerfAssignStmt{"branch_perf", {CreateExpr("TernaryOp(is_small_load, dim_product, base_cost)")}});

  EXPECT_NE(BuildStructuredPerfCanonicalKey(lhs), BuildStructuredPerfCanonicalKey(rhs));
}

TEST_F(TernaryOpsUtilsUnitTest, TestTryBreakdownPerfExprMatchStoreLt32Func) {
  const Expr expr = CreateExpr("((((-2.2 - (0.101 * block_dim)) * 2 * R * nio_size) + (8.89 * block_dim)) + 108.33)");
  const auto breakdown = TryBreakdownPerfExpr(expr, "lt_32b_perf");

  ASSERT_TRUE(breakdown.matched);
  EXPECT_EQ(breakdown.branch_semantic, "lt_32b_perf");
  EXPECT_EQ(breakdown.items.size(), 4U);
  EXPECT_EQ(breakdown.items[0].semantic_name, "data_size");
  EXPECT_EQ(Str(breakdown.items[0].expr), "((2 * R) * nio_size)");
  EXPECT_EQ(breakdown.items[1].semantic_name, "per_byte_cost");
  EXPECT_EQ(Str(breakdown.items[1].expr), "(-2.2 - (0.101 * block_dim))");
  EXPECT_EQ(breakdown.items[2].semantic_name, "transfer_cost");
  EXPECT_EQ(Str(breakdown.items[2].expr), "(((2 * R) * nio_size) * (-2.2 - (0.101 * block_dim)))");
  EXPECT_EQ(breakdown.items[3].semantic_name, "base_cost");
  EXPECT_EQ(Str(breakdown.items[3].expr), "((8.89 * block_dim) + 108.33)");
  EXPECT_EQ(Str(breakdown.final_expr), "(transfer_cost + base_cost)");
}

TEST_F(TernaryOpsUtilsUnitTest, TestTryBreakdownPerfExprMatchStoreFunc) {
  const Expr expr = CreateExpr("((((1 * block_dim) + 2) * (y * 2) + ((3 * block_dim) + 4)) * (x * y)) + 9");
  const auto breakdown = TryBreakdownPerfExpr(expr, "store_perf");

  ASSERT_TRUE(breakdown.matched);
  EXPECT_EQ(breakdown.branch_semantic, "store_perf");
  EXPECT_EQ(breakdown.items.size(), 9U);
  EXPECT_EQ(breakdown.items[0].semantic_name, "store_a_slope");
  EXPECT_EQ(Str(breakdown.items[0].expr), "1");
  EXPECT_EQ(breakdown.items[1].semantic_name, "store_a_base");
  EXPECT_EQ(Str(breakdown.items[1].expr), "2");
  EXPECT_EQ(breakdown.items[2].semantic_name, "store_a");
  EXPECT_EQ(Str(breakdown.items[2].expr), "((1 * block_dim) + 2)");
  EXPECT_EQ(breakdown.items[3].semantic_name, "store_b_slope");
  EXPECT_EQ(Str(breakdown.items[3].expr), "3");
  EXPECT_EQ(breakdown.items[4].semantic_name, "store_b_base");
  EXPECT_EQ(Str(breakdown.items[4].expr), "4");
  EXPECT_EQ(breakdown.items[5].semantic_name, "store_b");
  EXPECT_EQ(Str(breakdown.items[5].expr), "((3 * block_dim) + 4)");
  EXPECT_EQ(breakdown.items[6].semantic_name, "block_len");
  EXPECT_EQ(breakdown.items[6].value_type, SemanticExprValueType::kInt64);
  EXPECT_EQ(Str(breakdown.items[6].expr), "(y * 2)");
  EXPECT_EQ(breakdown.items[7].semantic_name, "block_count");
  EXPECT_EQ(breakdown.items[7].value_type, SemanticExprValueType::kInt64);
  EXPECT_EQ(Str(breakdown.items[7].expr), "(x * y)");
  EXPECT_EQ(breakdown.items[8].semantic_name, "head_cost");
  EXPECT_EQ(Str(breakdown.items[8].expr), "9");
  EXPECT_EQ(Str(breakdown.final_expr), "(((store_a * block_len) + store_b) * block_count + head_cost)");
}
TEST_F(TernaryOpsUtilsUnitTest, TestStructuredPerfDeclUsesSemanticBreakdownForStorePath) {
  TernaryOp ternary_op(CondType::K_LT, CreateExpr("store_size"), CreateExpr(512),
                       CreateExpr("((((1 * block_dim) + 2) * (y * 2) + ((3 * block_dim) + 4)) * (x * y)) + 9"),
                       CreateExpr("foo + bar + baz + qux + quux + corge + garply"));
  ternary_op.SetVariable(CreateExpr("branch_perf"));
  ternary_op.SetCondLabel("small_load");

  const StructuredPerfDecl decl = ternary_op.BuildStructuredPerfDecl("branch_perf");
  const auto &result_decl = std::get<PerfDeclStmt>(decl.block.stmts[0]);
  const auto &if_stmt = std::get<std::shared_ptr<PerfIfStmt>>(decl.block.stmts[2]);
  const auto &store_a_slope = std::get<PerfDeclStmt>(if_stmt->true_block->stmts[0]);
  const auto &store_a_base = std::get<PerfDeclStmt>(if_stmt->true_block->stmts[1]);
  const auto &store_a = std::get<PerfDeclStmt>(if_stmt->true_block->stmts[2]);
  const auto &store_b_slope = std::get<PerfDeclStmt>(if_stmt->true_block->stmts[3]);
  const auto &store_b_base = std::get<PerfDeclStmt>(if_stmt->true_block->stmts[4]);
  const auto &store_b = std::get<PerfDeclStmt>(if_stmt->true_block->stmts[5]);
  const auto &block_len = std::get<PerfDeclStmt>(if_stmt->true_block->stmts[6]);
  const auto &block_count = std::get<PerfDeclStmt>(if_stmt->true_block->stmts[7]);
  const auto &head_cost = std::get<PerfDeclStmt>(if_stmt->true_block->stmts[8]);
  const auto &true_assign = std::get<PerfAssignStmt>(if_stmt->true_block->stmts.back());
  const auto &false_assign = std::get<PerfAssignStmt>(if_stmt->false_block->stmts.back());
  EXPECT_EQ(result_decl.var_name, "branch_perf");
  EXPECT_FALSE(result_decl.has_init);
  EXPECT_EQ(store_a_slope.var_name, "store_a_slope");
  EXPECT_EQ(store_a_base.var_name, "store_a_base");
  EXPECT_EQ(store_a.var_name, "store_a");
  EXPECT_EQ(store_b_slope.var_name, "store_b_slope");
  EXPECT_EQ(store_b_base.var_name, "store_b_base");
  EXPECT_EQ(store_b.var_name, "store_b");
  EXPECT_EQ(block_len.var_name, "block_len");
  EXPECT_EQ(block_count.var_name, "block_count");
  EXPECT_EQ(head_cost.var_name, "head_cost");
  EXPECT_EQ(Str(true_assign.expr.expr), "(((store_a * block_len) + store_b) * block_count + head_cost)");
  EXPECT_EQ(Str(false_assign.expr.expr), "normal_load_perf");
}


TEST_F(TernaryOpsUtilsUnitTest, TestTryBreakdownPerfExprStoreNoMatchFallback) {
  const Expr expr = CreateExpr("(((block_dim + 2) * (y * 2) + ((3 * block_dim) + 4)) * (x * y)) + 9");
  const auto breakdown = TryBreakdownPerfExpr(expr, "store_perf");

  EXPECT_FALSE(breakdown.matched);
  EXPECT_TRUE(breakdown.items.empty());
  EXPECT_EQ(breakdown.branch_semantic, "store_perf");
  EXPECT_EQ(Str(breakdown.final_expr), "((((block_dim + 2) * (y * 2) + ((3 * block_dim) + 4)) * (x * y)) + 9)");
}

TEST_F(TernaryOpsUtilsUnitTest, TestTryBreakdownPerfExprNoMatchFallback) {
  const Expr expr = CreateExpr("(foo + bar)");
  const auto breakdown = TryBreakdownPerfExpr(expr, "normal_load_perf");

  EXPECT_FALSE(breakdown.matched);
  EXPECT_TRUE(breakdown.items.empty());
  EXPECT_EQ(breakdown.branch_semantic, "normal_load_perf");
  EXPECT_EQ(Str(breakdown.final_expr), "(foo + bar)");
}

TEST_F(TernaryOpsUtilsUnitTest, TestStructuredPerfDeclKeepsStoreFallbackBlockWhenNoMatch) {
  TernaryOp ternary_op(CondType::K_LT, CreateExpr("store_size"), CreateExpr(512),
                       CreateExpr("(((block_dim + 2) * (y * 2) + ((3 * block_dim) + 4)) * (x * y)) + 9"),
                       CreateExpr("foo + bar + baz + qux + quux + corge + garply"));
  ternary_op.SetVariable(CreateExpr("branch_perf"));
  ternary_op.SetCondLabel("small_load");

  const StructuredPerfDecl decl = ternary_op.BuildStructuredPerfDecl("branch_perf");
  const auto &if_stmt = std::get<std::shared_ptr<PerfIfStmt>>(decl.block.stmts[2]);
  const auto &true_decl = std::get<PerfDeclStmt>(if_stmt->true_block->stmts[0]);
  const auto &true_assign = std::get<PerfAssignStmt>(if_stmt->true_block->stmts.back());
  EXPECT_EQ(true_decl.var_name, "small_load_perf");
  EXPECT_EQ(Str(true_decl.init_expr.expr),
            "((((block_dim + 2) * (y * 2) + ((3 * block_dim) + 4)) * (x * y)) + 9)");
  EXPECT_EQ(Str(true_assign.expr.expr), "small_load_perf");
}

TEST_F(TernaryOpsUtilsUnitTest, TestBranchSemanticNamesAvoidDuplicatePerfSuffix) {
  const auto branch_names = BuildBranchSemanticNames("small_load_perf", CondType::K_LT,
                                                     CreateExpr("load_size"), CreateExpr(512));
  EXPECT_EQ(branch_names.true_branch_name, "small_load_perf");
  EXPECT_EQ(branch_names.false_branch_name, "non_small_load_perf");
}

TEST_F(TernaryOpsUtilsUnitTest, TestStructuredPerfDeclUsesSemanticBreakdownWhenMatched) {
  TernaryOp ternary_op(CondType::K_LT, CreateExpr("load_size"), CreateExpr(512),
                       CreateExpr("((((((x * y) * 2) / (y * 2)) * 32) / (7 + (3 / block_dim))) + 27) + (1 * (256 - (27 + (512 / (7 + (3 / block_dim)))))))"),
                       CreateExpr("((((x * y) * 2) / (7 + (3 / block_dim))) + 27) + (0 * (256 - (27 + (512 / (7 + (3 / block_dim))))))"));
  ternary_op.SetVariable(CreateExpr("branch_perf"));
  ternary_op.SetCondLabel("small_load");

  const StructuredPerfDecl decl = ternary_op.BuildStructuredPerfDecl("branch_perf");
  const auto &result_decl = std::get<PerfDeclStmt>(decl.block.stmts[0]);
  const auto &dim_product_decl = std::get<PerfDeclStmt>(decl.block.stmts[2]);
  const auto &block_len_decl = std::get<PerfDeclStmt>(decl.block.stmts[3]);
  const auto &data_size_decl = std::get<PerfInlineBranchDecl>(decl.block.stmts[4]);
  const auto &throughput_decl = std::get<PerfDeclStmt>(decl.block.stmts[5]);
  const auto &cycles_decl = std::get<PerfInlineBranchDecl>(decl.block.stmts[6]);
  const auto &head_cost_decl = std::get<PerfDeclStmt>(decl.block.stmts[7]);
  const auto &penalty_decl = std::get<PerfInlineBranchDecl>(decl.block.stmts[8]);
  const auto &assign_stmt = std::get<PerfAssignStmt>(decl.block.stmts[9]);
  EXPECT_EQ(result_decl.var_name, "branch_perf");
  EXPECT_FALSE(result_decl.has_init);
  EXPECT_EQ(dim_product_decl.var_name, "dim_product");
  EXPECT_EQ(Str(dim_product_decl.init_expr.expr), "(x * y)");
  EXPECT_EQ(block_len_decl.var_name, "block_len");
  EXPECT_EQ(Str(block_len_decl.init_expr.expr), "(y * 2)");
  EXPECT_EQ(data_size_decl.var_name, "data_size");
  EXPECT_EQ(Str(data_size_decl.true_expr.expr), "((((x * y) * 2) / (y * 2)) * 32)");
  EXPECT_EQ(Str(data_size_decl.false_expr.expr), "((x * y) * 2)");
  EXPECT_EQ(throughput_decl.var_name, "throughput");
  EXPECT_EQ(Str(throughput_decl.init_expr.expr), "(7 + (3 / block_dim))");
  EXPECT_EQ(cycles_decl.var_name, "cycles");
  EXPECT_EQ(Str(cycles_decl.true_expr.expr), "(((((x * y) * 2) / (y * 2)) * 32) / (7 + (3 / block_dim)))");
  EXPECT_EQ(Str(cycles_decl.false_expr.expr), "(((x * y) * 2) / (7 + (3 / block_dim)))");
  EXPECT_EQ(head_cost_decl.var_name, "head_cost");
  EXPECT_EQ(Str(head_cost_decl.init_expr.expr), "27");
  EXPECT_EQ(penalty_decl.var_name, "penalty");
  EXPECT_EQ(Str(penalty_decl.true_expr.expr), "(1 * (256 - (27 + (512 / (7 + (3 / block_dim))))))");
  EXPECT_EQ(Str(penalty_decl.false_expr.expr), "(0 * (256 - (27 + (512 / (7 + (3 / block_dim))))))");
  EXPECT_EQ(Str(assign_stmt.expr.expr), "((cycles + head_cost) + penalty)");
}

TEST_F(TernaryOpsUtilsUnitTest, TestStructuredPerfDeclFlattensSimpleNoMatchLeafBranch) {
  TernaryOp ternary_op(CondType::K_LT, CreateExpr("load_size"), CreateExpr(512),
                       CreateExpr("foo + bar + baz + qux + quux + corge + grault"),
                       CreateExpr("foo + bar + baz + qux + quux + corge + garply"));
  ternary_op.SetVariable(CreateExpr("branch_perf"));
  ternary_op.SetCondLabel("small_load");

  const StructuredPerfDecl decl = ternary_op.BuildStructuredPerfDecl("branch_perf");
  const auto &true_decl = std::get<PerfDeclStmt>(decl.block.stmts[2]);
  const auto &false_decl = std::get<PerfDeclStmt>(decl.block.stmts[3]);
  const auto &assign_stmt = std::get<PerfInlineBranchExpr>(decl.block.stmts[4]);
  EXPECT_EQ(true_decl.var_name, "small_load_perf");
  EXPECT_EQ(false_decl.var_name, "normal_load_perf");
  EXPECT_EQ(Str(true_decl.init_expr.expr), "((((((foo + bar) + baz) + qux) + quux) + corge) + grault)");
  EXPECT_EQ(Str(false_decl.init_expr.expr), "((((((foo + bar) + baz) + qux) + quux) + corge) + garply)");
  EXPECT_EQ(assign_stmt.var_name, "branch_perf");
  EXPECT_EQ(assign_stmt.cond_name, "is_small_load");
  EXPECT_EQ(Str(assign_stmt.true_expr.expr), "small_load_perf");
  EXPECT_EQ(Str(assign_stmt.false_expr.expr), "normal_load_perf");
}

TEST_F(TernaryOpsUtilsUnitTest, TestStructuredPerfDeclKeepsFallbackBlockWhenNoMatch) {
  TernaryOp ternary_op(CondType::K_LT, CreateExpr("load_size"), CreateExpr(512),
                       CreateExpr("foo + bar + baz + qux + quux + corge + grault"),
                       CreateExpr("foo + bar + baz + qux + quux + corge + garply"));
  ternary_op.SetVariable(CreateExpr("branch_perf"));
  ternary_op.SetCondLabel("custom_branch");

  const StructuredPerfDecl decl = ternary_op.BuildStructuredPerfDecl("branch_perf");
  const auto &if_stmt = std::get<std::shared_ptr<PerfIfStmt>>(decl.block.stmts[2]);
  const auto &true_decl = std::get<PerfDeclStmt>(if_stmt->true_block->stmts[0]);
  const auto &false_decl = std::get<PerfDeclStmt>(if_stmt->false_block->stmts[0]);
  const auto &true_assign = std::get<PerfAssignStmt>(if_stmt->true_block->stmts.back());
  const auto &false_assign = std::get<PerfAssignStmt>(if_stmt->false_block->stmts.back());
  EXPECT_EQ(true_decl.var_name, "custom_branch_true_perf");
  EXPECT_EQ(false_decl.var_name, "non_custom_branch_perf");
  EXPECT_EQ(Str(true_decl.init_expr.expr), "((((((foo + bar) + baz) + qux) + quux) + corge) + grault)");
  EXPECT_EQ(Str(false_decl.init_expr.expr), "((((((foo + bar) + baz) + qux) + quux) + corge) + garply)");
  EXPECT_EQ(Str(true_assign.expr.expr), "custom_branch_true_perf");
  EXPECT_EQ(Str(false_assign.expr.expr), "non_custom_branch_perf");
}

} //namespace
