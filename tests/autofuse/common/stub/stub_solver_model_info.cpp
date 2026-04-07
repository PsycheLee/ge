/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "stub_solver_model_info.h"

namespace {
struct SolverExprContext {
  att::Expr expr_m;
  att::Expr expr_tilem;
  att::Expr expr_stepm;
  att::Expr expr_basem;
  att::Expr expr_n;
  att::Expr expr_tilen;
  att::Expr expr_stepn;
  att::Expr expr_basen;
  att::Expr expr_k;
};

void InitDefaultExpr(const ge::ExprType expr_type, att::Expr &default_expr, bool &is_const)
{
  is_const = true;
  if (expr_type == ge::ExprType::kExprConstantRation) {
    default_expr = ge::Symbol(8, "tmp") / ge::Symbol(3, "tmp");
    return;
  }
  if (expr_type == ge::ExprType::kExprConstantInteger) {
    default_expr = ge::Symbol(16, "tmp");
    return;
  }
  if (expr_type == ge::ExprType::kExprVariable) {
    is_const = false;
  }
}

void BuildMArgList(att::ModelInfo &model_info, const bool is_const, const att::Expr &default_expr,
                   const uint32_t m_align, SolverExprContext &ctx)
{
  ctx.expr_m = is_const ? default_expr : att::CreateExpr("m_size");
  ctx.expr_tilem = is_const ? default_expr : att::CreateExpr("tilem_size");
  ctx.expr_stepm = is_const ? default_expr : att::CreateExpr("stepm_size");
  ctx.expr_basem = att::CreateExpr("basem_size");

  att::SymVarInfoPtr sym_m = std::make_shared<att::SymVarInfo>(ctx.expr_m);
  att::SymVarInfoPtr sym_tilem = std::make_shared<att::SymVarInfo>(ctx.expr_tilem);
  sym_tilem->align = ge::Symbol(16);
  sym_tilem->related_scope = {att::HardwareDef::L2};
  att::SymVarInfoPtr sym_stepm = std::make_shared<att::SymVarInfo>(ctx.expr_stepm);
  sym_stepm->align = ge::Symbol(16);
  sym_stepm->related_scope = {att::HardwareDef::L1, att::HardwareDef::CORENUM};
  att::SymVarInfoPtr sym_basem = std::make_shared<att::SymVarInfo>(ctx.expr_basem);
  sym_basem->align = ge::Symbol(16);
  sym_basem->related_scope = {att::HardwareDef::L0A, att::HardwareDef::L0C};

  att::AttAxisPtr m = std::make_shared<att::AttAxis>();
  att::AttAxisPtr tilem = std::make_shared<att::AttAxis>();
  att::AttAxisPtr stepm = std::make_shared<att::AttAxis>();
  att::AttAxisPtr basem = std::make_shared<att::AttAxis>();

  m->name = "m";
  m->axis_pos = att::AxisPosition::ORIGIN;
  m->bind_multicore = false;
  m->is_last = false;
  m->is_node_innerest_dim = false;
  sym_m->value_range.first = 1;
  sym_m->value_range.second = 10000;
  sym_m->align = ge::Symbol(m_align);
  m->size = sym_m;

  std::map<uint32_t, std::vector<int64_t>> map_info;
  map_info[0] = {1, 2};
  map_info[1] = {INT64_MAX};
  map_info[2] = {3};
  map_info[3] = {4};

  tilem->name = "tilem";
  tilem->axis_pos = att::AxisPosition::INNER;
  tilem->bind_multicore = false;
  tilem->is_last = false;
  tilem->is_node_innerest_dim = true;
  tilem->size = sym_tilem;
  tilem->orig_axis.push_back(m.get());
  tilem->from_axis = {m.get()};

  stepm->name = "stepm";
  stepm->axis_pos = att::AxisPosition::INNER;
  stepm->bind_multicore = true;
  stepm->is_last = false;
  stepm->is_node_innerest_dim = true;
  stepm->size = sym_stepm;
  stepm->orig_axis.push_back(m.get());
  stepm->from_axis = {tilem.get()};

  basem->name = "basem";
  basem->axis_pos = att::AxisPosition::INNER;
  basem->bind_multicore = false;
  basem->is_last = true;
  basem->is_node_innerest_dim = true;
  basem->size = sym_basem;
  basem->orig_axis.push_back(m.get());
  basem->from_axis = {stepm.get()};

  model_info.arg_list.emplace_back(m);
  model_info.arg_list.emplace_back(tilem);
  model_info.arg_list.emplace_back(stepm);
  model_info.arg_list.emplace_back(basem);
}

void BuildNArgList(att::ModelInfo &model_info, const bool is_const, const att::Expr &default_expr, SolverExprContext &ctx)
{
  ctx.expr_n = is_const ? default_expr : att::CreateExpr("n_size");
  ctx.expr_tilen = is_const ? default_expr : att::CreateExpr("tilen_size");
  ctx.expr_stepn = is_const ? default_expr : att::CreateExpr("stepn_size");
  ctx.expr_basen = is_const ? default_expr : att::CreateExpr("basen_size");

  att::SymVarInfoPtr sym_n = std::make_shared<att::SymVarInfo>(ctx.expr_n);
  att::SymVarInfoPtr sym_tilen = std::make_shared<att::SymVarInfo>(ctx.expr_tilen);
  sym_tilen->align = ge::Symbol(16);
  sym_tilen->related_scope = {att::HardwareDef::L2};
  att::SymVarInfoPtr sym_stepn = std::make_shared<att::SymVarInfo>(ctx.expr_stepn);
  sym_stepn->align = ge::Symbol(128);
  sym_stepn->related_scope = {att::HardwareDef::L1, att::HardwareDef::CORENUM};
  att::SymVarInfoPtr sym_basen = std::make_shared<att::SymVarInfo>(ctx.expr_basen);
  sym_basen->align = ge::Symbol(16);
  sym_basen->related_scope = {att::HardwareDef::L0B, att::HardwareDef::L0C};

  att::AttAxisPtr n = std::make_shared<att::AttAxis>();
  att::AttAxisPtr tilen = std::make_shared<att::AttAxis>();
  att::AttAxisPtr stepn = std::make_shared<att::AttAxis>();
  att::AttAxisPtr basen = std::make_shared<att::AttAxis>();

  n->name = "n";
  n->axis_pos = att::AxisPosition::ORIGIN;
  n->bind_multicore = false;
  n->is_last = false;
  n->is_node_innerest_dim = false;
  n->size = sym_n;

  tilen->name = "tilen";
  tilen->axis_pos = att::AxisPosition::INNER;
  tilen->bind_multicore = false;
  tilen->is_last = false;
  tilen->is_node_innerest_dim = true;
  tilen->size = sym_tilen;
  tilen->orig_axis.push_back(n.get());
  tilen->from_axis = {n.get()};

  stepn->name = "stepn";
  stepn->axis_pos = att::AxisPosition::INNER;
  stepn->bind_multicore = true;
  stepn->is_last = false;
  stepn->is_node_innerest_dim = true;
  stepn->size = sym_stepn;
  stepn->orig_axis.push_back(n.get());
  stepn->from_axis = {tilen.get()};

  basen->name = "basen";
  basen->axis_pos = att::AxisPosition::INNER;
  basen->bind_multicore = false;
  basen->is_last = true;
  basen->is_node_innerest_dim = true;
  basen->size = sym_basen;
  basen->orig_axis.push_back(n.get());
  basen->from_axis = {stepn.get()};

  model_info.arg_list.emplace_back(n);
  model_info.arg_list.emplace_back(tilen);
  model_info.arg_list.emplace_back(stepn);
  model_info.arg_list.emplace_back(basen);
}

void BuildKArg(att::ModelInfo &model_info, SolverExprContext &ctx)
{
  ctx.expr_k = att::CreateExpr("k_size");
  att::SymConstInfoPtr sym_k = std::make_shared<att::SymConstInfo>(ctx.expr_k);
  sym_k->const_value = 128u;
  att::AttAxisPtr k = std::make_shared<att::AttAxis>();
  k->name = "k";
  k->axis_pos = att::AxisPosition::ORIGIN;
  k->bind_multicore = false;
  k->is_last = false;
  k->is_node_innerest_dim = false;
  k->size = sym_k;
  model_info.arg_list.emplace_back(k);
}

void FillModelInfo(att::ModelInfo &model_info, const SolverExprContext &ctx)
{
  att::Expr l0a_occupy = ctx.expr_basem * ctx.expr_k * att::CreateExpr(4);
  att::Expr l0b_occupy = ctx.expr_k * ctx.expr_basen * att::CreateExpr(4);
  att::Expr l0c_occupy = ctx.expr_basem * ctx.expr_basen * att::CreateExpr(4);
  att::Expr l1_occupy = (ctx.expr_k * ctx.expr_stepm * att::CreateExpr(4)) +
                        (ctx.expr_k * ctx.expr_stepn * att::CreateExpr(4));
  att::Expr l2_occupy = (ctx.expr_tilen * ctx.expr_tilem * att::CreateExpr(2)) +
                        ((ctx.expr_tilen + ctx.expr_tilem) * ctx.expr_k * att::CreateExpr(2));
  att::Expr core_num = ((ctx.expr_tilem / ctx.expr_stepm) * (ctx.expr_tilen / ctx.expr_stepn));

  model_info.hardware_cons[att::HardwareDef::L0A] = l0a_occupy;
  model_info.hardware_cons[att::HardwareDef::L0B] = l0b_occupy;
  model_info.hardware_cons[att::HardwareDef::L0C] = l0c_occupy;
  model_info.hardware_cons[att::HardwareDef::L1] = l1_occupy;
  model_info.hardware_cons[att::HardwareDef::L2] = l2_occupy;
  model_info.hardware_cons[att::HardwareDef::UB] = ctx.expr_m * att::CreateExpr(10);
  model_info.hardware_cons[att::HardwareDef::CORENUM] = core_num;

  att::Expr mac = ((ctx.expr_basem * ctx.expr_basen * ctx.expr_k) / (att::CreateExpr(16) * att::CreateExpr(256)));
  att::Expr mte = (((ctx.expr_stepm * ctx.expr_k) / att::CreateExpr(32)) +
                   ((ctx.expr_stepn * ctx.expr_k) / att::CreateExpr(32)));
  model_info.objects[att::PipeType::AIC_MAC] = mac;
  model_info.objects[att::PipeType::AIC_MTE2] = mte;
  model_info.tiling_case_id = 0;
  model_info.eq_exprs[att::kFatherToChildNoTail].push_back(std::pair(ctx.expr_stepm, ctx.expr_basem));
  model_info.eq_exprs[att::kFatherToChildNoTail].push_back(std::pair(ctx.expr_stepn, ctx.expr_basen));
  model_info.leq_exprs[att::kFatherToChildLarger].push_back((ctx.expr_tilem - ctx.expr_stepm));
  model_info.leq_exprs[att::kFatherToChildLarger].push_back((ctx.expr_tilen - ctx.expr_stepn));
  model_info.container_exprs["Q1"] = (ctx.expr_m + ctx.expr_n);
  model_info.tensor_exprs["MATMUL_OUTPUT1"] = (ctx.expr_m + ctx.expr_n);
  model_info.output_size = 1;
}
}  // namespace

namespace att {
ModelInfo CreateModelInfo(const uint32_t m_align, const ge::ExprType expr_type)
{
  ModelInfo model_info;
  Expr default_expr;
  bool is_const = true;
  InitDefaultExpr(expr_type, default_expr, is_const);

  SolverExprContext ctx;
  BuildMArgList(model_info, is_const, default_expr, m_align, ctx);

  Optional test_optional;
  test_optional.optional_name = "test";
  test_optional.data_type = "int32_t";
  test_optional.min_value = "1";
  test_optional.max_value = "100";
  InputTensor input_tensor;
  input_tensor.data_type = 1;

  BuildNArgList(model_info, is_const, default_expr, ctx);
  BuildKArg(model_info, ctx);
  FillModelInfo(model_info, ctx);
  return model_info;
}
}  // namespace att
