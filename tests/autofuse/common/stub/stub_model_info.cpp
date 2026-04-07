/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include "stub_model_info.h"
#include "reuse_group_utils/reuse_group_utils.h"

namespace {
struct MatmulExprContext {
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

struct L2TileExprContext {
  att::Expr expr_corenum;
  att::Expr expr_m;
  att::Expr expr_tilem;
  att::Expr expr_basem;
  att::Expr expr_n;
  att::Expr expr_tilen;
  att::Expr expr_basen;
  att::Expr expr_k;
  att::Expr expr_stepka;
  att::Expr expr_stepkb;
  att::Expr expr_basek;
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

void BuildCreateModelInfoMArgs(att::ModelInfo &model_info, const bool is_const, const att::Expr &default_expr,
                               MatmulExprContext &ctx)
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
  m->size = sym_m;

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

void BuildCreateModelInfoNArgs(att::ModelInfo &model_info, MatmulExprContext &ctx)
{
  ctx.expr_n = att::CreateExpr("n_size");
  ctx.expr_tilen = att::CreateExpr("tilen_size");
  ctx.expr_stepn = att::CreateExpr("stepn_size");
  ctx.expr_basen = att::CreateExpr("basen_size");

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

void BuildCreateModelInfoKArg(att::ModelInfo &model_info, MatmulExprContext &ctx)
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

void FillCreateModelInfo(att::ModelInfo &model_info, const MatmulExprContext &ctx)
{
  att::Expr l0a_occupy = ctx.expr_basem * ctx.expr_k * att::CreateExpr(4);
  att::Expr l0b_occupy = ctx.expr_k * ctx.expr_basen * att::CreateExpr(4);
  att::Expr l0c_occupy = ctx.expr_basem * ctx.expr_basen * att::CreateExpr(4);
  att::Expr l1_occupy = (ctx.expr_k * ctx.expr_stepm * att::CreateExpr(4)) +
                        (ctx.expr_k * ctx.expr_stepn * att::CreateExpr(4));
  att::Expr l2_occupy = (ctx.expr_tilen * ctx.expr_tilem * att::CreateExpr(2)) +
                        ((ctx.expr_tilen + ctx.expr_tilem) * ctx.expr_k * att::CreateExpr(2));
  att::Expr core_num = (ctx.expr_tilem / ctx.expr_stepm) * (ctx.expr_tilen / ctx.expr_stepn);

  model_info.hardware_cons[att::HardwareDef::L0A] = l0a_occupy;
  model_info.hardware_cons[att::HardwareDef::L0B] = l0b_occupy;
  model_info.hardware_cons[att::HardwareDef::L0C] = l0c_occupy;
  model_info.hardware_cons[att::HardwareDef::L1] = l1_occupy;
  model_info.hardware_cons[att::HardwareDef::L2] = l2_occupy;
  model_info.hardware_cons[att::HardwareDef::CORENUM] = core_num;
  model_info.hardware_cons[att::HardwareDef::UB] = att::CreateExpr(0L);

  att::Expr mac = (ctx.expr_basem * ctx.expr_basen * ctx.expr_k) / (att::CreateExpr(16) * att::CreateExpr(256));
  att::Expr mte = (((ctx.expr_stepm * ctx.expr_k) / att::CreateExpr(32)) +
                   ((ctx.expr_stepn * ctx.expr_k) / att::CreateExpr(32)));
  model_info.objects[att::PipeType::AIC_MAC] = mac;
  model_info.objects[att::PipeType::AIC_MTE2] = mte;
  model_info.tiling_case_id = 0;
  model_info.eq_exprs[att::kFatherToChildNoTail].push_back(std::pair(ctx.expr_stepm, ctx.expr_basem));
  model_info.eq_exprs[att::kFatherToChildNoTail].push_back(std::pair(ctx.expr_stepn, ctx.expr_basen));
  model_info.leq_exprs[att::kFatherToChildLarger].push_back((ctx.expr_tilem - ctx.expr_m));
  model_info.leq_exprs[att::kFatherToChildLarger].push_back((ctx.expr_stepm - ctx.expr_tilem));
  model_info.leq_exprs[att::kFatherToChildLarger].push_back((ctx.expr_tilen - ctx.expr_n));
  model_info.leq_exprs[att::kFatherToChildLarger].push_back((ctx.expr_stepn - ctx.expr_tilen));
  model_info.output_size = 1;
}

void BuildCoreAxis(att::ModelInfo &model_info, L2TileExprContext &ctx)
{
  ctx.expr_corenum = att::CreateExpr("block_dim");
  att::SymVarInfoPtr sym_corenum = std::make_shared<att::SymVarInfo>(ctx.expr_corenum);
  att::AttAxisPtr core = std::make_shared<att::AttAxis>();
  core->name = "corenum";
  core->axis_pos = att::AxisPosition::ORIGIN;
  core->bind_multicore = false;
  core->is_last = false;
  core->is_node_innerest_dim = false;
  core->size = sym_corenum;
  model_info.arg_list.emplace_back(core);
}

void BuildL2TileMArgs(att::ModelInfo &model_info, L2TileExprContext &ctx)
{
  ctx.expr_m = att::CreateExpr("m_size");
  ctx.expr_tilem = att::CreateExpr("tilem_size");
  ctx.expr_basem = att::CreateExpr("basem_size");

  att::SymVarInfoPtr sym_m = std::make_shared<att::SymVarInfo>(ctx.expr_m);
  att::SymVarInfoPtr sym_tilem = std::make_shared<att::SymVarInfo>(ctx.expr_tilem);
  sym_tilem->align = ge::Symbol(16);
  sym_tilem->related_scope = {att::HardwareDef::L2};
  att::SymVarInfoPtr sym_basem = std::make_shared<att::SymVarInfo>(ctx.expr_basem);
  sym_basem->align = ge::Symbol(16);
  sym_basem->related_scope = {att::HardwareDef::L0A, att::HardwareDef::L0C, att::HardwareDef::L1};

  att::AttAxisPtr m = std::make_shared<att::AttAxis>();
  att::AttAxisPtr tilem = std::make_shared<att::AttAxis>();
  att::AttAxisPtr basem = std::make_shared<att::AttAxis>();

  m->name = "m";
  m->axis_pos = att::AxisPosition::ORIGIN;
  m->bind_multicore = false;
  m->is_last = false;
  m->is_node_innerest_dim = false;
  m->size = sym_m;

  tilem->name = "tilem";
  tilem->axis_pos = att::AxisPosition::INNER;
  tilem->bind_multicore = false;
  tilem->is_last = false;
  tilem->is_node_innerest_dim = true;
  tilem->size = sym_tilem;
  tilem->orig_axis.push_back(m.get());
  tilem->from_axis = {m.get()};

  basem->name = "basem";
  basem->axis_pos = att::AxisPosition::INNER;
  basem->bind_multicore = false;
  basem->is_last = true;
  basem->is_node_innerest_dim = false;
  basem->size = sym_basem;
  basem->orig_axis.push_back(m.get());
  basem->from_axis = {tilem.get()};

  model_info.arg_list.emplace_back(m);
  model_info.arg_list.emplace_back(tilem);
  model_info.arg_list.emplace_back(basem);
}

void BuildL2TileNArgs(att::ModelInfo &model_info, L2TileExprContext &ctx)
{
  ctx.expr_n = att::CreateExpr("n_size");
  ctx.expr_tilen = att::CreateExpr("tilen_size");
  ctx.expr_basen = att::CreateExpr("basen_size");

  att::SymVarInfoPtr sym_n = std::make_shared<att::SymVarInfo>(ctx.expr_n);
  att::SymVarInfoPtr sym_tilen = std::make_shared<att::SymVarInfo>(ctx.expr_tilen);
  sym_tilen->align = ge::Symbol(16);
  sym_tilen->related_scope = {att::HardwareDef::L2};
  att::SymVarInfoPtr sym_basen = std::make_shared<att::SymVarInfo>(ctx.expr_basen);
  sym_basen->align = ge::Symbol(16);
  sym_basen->related_scope = {att::HardwareDef::L0B, att::HardwareDef::L0C, att::HardwareDef::L1};

  att::AttAxisPtr n = std::make_shared<att::AttAxis>();
  att::AttAxisPtr tilen = std::make_shared<att::AttAxis>();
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

  basen->name = "basen";
  basen->axis_pos = att::AxisPosition::INNER;
  basen->bind_multicore = false;
  basen->is_last = true;
  basen->is_node_innerest_dim = true;
  basen->size = sym_basen;
  basen->orig_axis.push_back(n.get());
  basen->from_axis = {tilen.get()};

  model_info.arg_list.emplace_back(n);
  model_info.arg_list.emplace_back(tilen);
  model_info.arg_list.emplace_back(basen);
}

void BuildL2TileKArgs(att::ModelInfo &model_info, L2TileExprContext &ctx)
{
  ctx.expr_k = att::CreateExpr("k_size");
  ctx.expr_stepka = att::CreateExpr("stepka_size");
  ctx.expr_stepkb = att::CreateExpr("stepkb_size");
  ctx.expr_basek = att::CreateExpr("basek_size");

  att::SymVarInfoPtr sym_k = std::make_shared<att::SymVarInfo>(ctx.expr_k);
  att::SymVarInfoPtr sym_stepka = std::make_shared<att::SymVarInfo>(ctx.expr_stepka);
  sym_stepka->align = ge::Symbol(256);
  sym_stepka->related_scope = {att::HardwareDef::L1};
  att::SymVarInfoPtr sym_stepkb = std::make_shared<att::SymVarInfo>(ctx.expr_stepkb);
  sym_stepkb->align = ge::Symbol(16);
  sym_stepkb->related_scope = {att::HardwareDef::L1};
  att::SymVarInfoPtr sym_basek = std::make_shared<att::SymVarInfo>(ctx.expr_basek);
  sym_basek->align = ge::Symbol(16);
  sym_basek->related_scope = {att::HardwareDef::L0A, att::HardwareDef::L0B};

  att::AttAxisPtr k = std::make_shared<att::AttAxis>();
  k->name = "k";
  k->axis_pos = att::AxisPosition::ORIGIN;
  k->bind_multicore = false;
  k->is_last = false;
  k->is_node_innerest_dim = false;
  k->size = sym_k;

  att::AttAxisPtr stepka = std::make_shared<att::AttAxis>();
  stepka->name = "stepka";
  stepka->axis_pos = att::AxisPosition::INNER;
  stepka->bind_multicore = false;
  stepka->is_last = false;
  stepka->is_node_innerest_dim = true;
  stepka->size = sym_stepka;
  stepka->orig_axis.push_back(k.get());
  stepka->from_axis = {k.get()};

  att::AttAxisPtr stepkb = std::make_shared<att::AttAxis>();
  stepkb->name = "stepkb";
  stepkb->axis_pos = att::AxisPosition::INNER;
  stepkb->bind_multicore = false;
  stepkb->is_last = false;
  stepkb->is_node_innerest_dim = true;
  stepkb->size = sym_stepkb;
  stepkb->orig_axis.push_back(k.get());
  stepkb->from_axis = {stepka.get()};

  att::AttAxisPtr basek = std::make_shared<att::AttAxis>();
  basek->name = "basek";
  basek->axis_pos = att::AxisPosition::INNER;
  basek->bind_multicore = false;
  basek->is_last = true;
  basek->is_node_innerest_dim = false;
  basek->size = sym_basek;
  basek->orig_axis.push_back(k.get());
  basek->from_axis = {stepkb.get()};

  model_info.arg_list.emplace_back(k);
  model_info.arg_list.emplace_back(stepka);
  model_info.arg_list.emplace_back(stepkb);
  model_info.arg_list.emplace_back(basek);
}

void FillL2TileModelInfo(att::ModelInfo &model_info, const L2TileExprContext &ctx)
{
  att::Expr l0a_occupy = ctx.expr_basem * ctx.expr_basek * att::CreateExpr(4);
  att::Expr l0b_occupy = ctx.expr_basek * ctx.expr_basen * att::CreateExpr(4);
  att::Expr l0c_occupy = ctx.expr_basem * ctx.expr_basen * att::CreateExpr(4);
  att::Expr l1_occupy = (ctx.expr_stepka * ctx.expr_basem * att::CreateExpr(4)) +
                        (ctx.expr_stepkb * ctx.expr_basen * att::CreateExpr(4));
  att::Expr l2_occupy = (ctx.expr_tilen * ctx.expr_tilem * att::CreateExpr(2)) +
                        ((ctx.expr_tilen + ctx.expr_tilem) * ctx.expr_k * att::CreateExpr(2));
  model_info.hardware_cons[att::HardwareDef::L0A] = l0a_occupy;
  model_info.hardware_cons[att::HardwareDef::L0B] = l0b_occupy;
  model_info.hardware_cons[att::HardwareDef::L0C] = l0c_occupy;
  model_info.hardware_cons[att::HardwareDef::L1] = l1_occupy;
  model_info.hardware_cons[att::HardwareDef::L2] = l2_occupy;
  model_info.hardware_cons[att::HardwareDef::UB] = att::CreateExpr(0L);

  att::Expr tile_cnt = ((ctx.expr_n / ctx.expr_tilen) * (ctx.expr_m / ctx.expr_tilem));
  att::Expr base_cnt = ge::sym::Max(ge::sym::kSymbolOne,
                                    (((ctx.expr_tilem * ctx.expr_tilen) / (ctx.expr_basem * ctx.expr_basen)) /
                                     att::CreateExpr("block_dim")));
  att::Expr al1_cnt = (ctx.expr_k / ctx.expr_stepka);
  att::Expr bl1_cnt = (ctx.expr_stepka / ctx.expr_stepkb);
  att::Expr l0_cnt = (ctx.expr_stepkb / ctx.expr_basek);
  att::Expr l1_cnt = (al1_cnt * bl1_cnt);
  att::Expr base_fixpipe_cost = ((ctx.expr_basem * ctx.expr_basen * att::CreateExpr(4)) / att::CreateExpr(32));
  att::Expr al1_mte2 = (((ctx.expr_basem * ctx.expr_stepka * att::CreateExpr(2)) /
                         (att::CreateExpr(32) / ge::sym::Max(ge::sym::kSymbolOne,
                                                             (att::CreateExpr(256) / ctx.expr_stepka)))) +
                        att::CreateExpr(210));
  std::cout << "AL1 mte2: " << al1_mte2 << std::endl;
  att::Expr bl1_mte2 = (((ctx.expr_basen * ctx.expr_stepkb * att::CreateExpr(2)) /
                         (att::CreateExpr(32) / ge::sym::Max(ge::sym::kSymbolOne,
                                                             (att::CreateExpr(256) / ctx.expr_basen)))) +
                        att::CreateExpr(210));
  std::cout << "BL1 mte2: " << bl1_mte2 << std::endl;
  att::Expr mac = (((tile_cnt * base_cnt * l1_cnt * l0_cnt)) * (ctx.expr_basem * ctx.expr_basen * ctx.expr_k) /
                   (att::CreateExpr(16) * att::CreateExpr(256)));
  att::Expr mte2 = (tile_cnt * base_cnt * al1_cnt * (al1_mte2 + (bl1_cnt * bl1_mte2)));
  std::cout << "mte2: " << mte2 << std::endl;
  att::Expr fixpipe = (tile_cnt * base_cnt * base_fixpipe_cost);

  model_info.objects[att::PipeType::AIC_MAC] = mac;
  model_info.objects[att::PipeType::AIC_MTE2] = mte2;
  model_info.objects[att::PipeType::AIC_FIXPIPE] = fixpipe;
  model_info.tiling_case_id = 1;
  model_info.eq_exprs[att::kFatherToChildNoTail].push_back(std::pair(ctx.expr_stepka, ctx.expr_stepkb));
  model_info.eq_exprs[att::kFatherToChildNoTail].push_back(std::pair(ctx.expr_tilen, ctx.expr_basen));
  model_info.eq_exprs[att::kFatherToChildNoTail].push_back(std::pair(ctx.expr_tilem, ctx.expr_basem));
  model_info.eq_exprs[att::kFatherToChildNoTail].push_back(std::pair(ctx.expr_stepkb, ctx.expr_basek));
  model_info.leq_exprs[att::kFatherToChildLarger].push_back((ctx.expr_tilem - ctx.expr_m));
  model_info.leq_exprs[att::kFatherToChildLarger].push_back((ctx.expr_tilen - ctx.expr_n));
  model_info.leq_exprs[att::kFatherToChildLarger].push_back((ctx.expr_stepka - ctx.expr_k));
  model_info.container_exprs["Q1"] = (ctx.expr_m + ctx.expr_n);
  model_info.tensor_exprs["MATMUL_OUTPUT1"] = (ctx.expr_m + ctx.expr_n);
  model_info.output_size = 1;
}
}  // namespace

namespace att {
ModelInfo CreateModelInfo(const ge::ExprType expr_type)
{
  ModelInfo model_info;
  Expr default_expr;
  bool is_const = true;
  InitDefaultExpr(expr_type, default_expr, is_const);

  MatmulExprContext ctx;
  BuildCreateModelInfoMArgs(model_info, is_const, default_expr, ctx);

  Optional test_optional;
  test_optional.optional_name = "test";
  test_optional.data_type = "int32_t";
  test_optional.min_value = "1";
  test_optional.max_value = "100";

  BuildCreateModelInfoNArgs(model_info, ctx);
  BuildCreateModelInfoKArg(model_info, ctx);
  FillCreateModelInfo(model_info, ctx);
  return model_info;
}

ModelInfo GetMatmulL2TileInfo()
{
  ModelInfo model_info;
  L2TileExprContext ctx;
  BuildCoreAxis(model_info, ctx);
  BuildL2TileMArgs(model_info, ctx);
  BuildL2TileNArgs(model_info, ctx);
  BuildL2TileKArgs(model_info, ctx);
  FillL2TileModelInfo(model_info, ctx);
  return model_info;
}

ModelInfo CreateCeilingModel()
{
  ModelInfo model_info;
  Expr expr_s1 = CreateExpr("s1_size");
  Expr expr_s2 = CreateExpr("s2_size");
  Expr expr_s2t = CreateExpr("s2t_size");
  Expr expr_s2T = ge::sym::Ceiling(expr_s2 / expr_s2t);
  Expr expr_s1s2T = (expr_s1 * expr_s2T);
  Expr expr_s1s2Tb = CreateExpr("s1s2Tb_size");
  SymVarInfoPtr sym_s1 = std::make_shared<SymVarInfo>(expr_s1);
  SymVarInfoPtr sym_s2 = std::make_shared<SymVarInfo>(expr_s2);
  SymVarInfoPtr sym_s2t = std::make_shared<SymVarInfo>(expr_s2t);
  SymVarInfoPtr sym_s1s2Tb = std::make_shared<SymVarInfo>(expr_s1s2Tb);

  AttAxisPtr s1 = std::make_shared<AttAxis>();
  s1->name = "s1";
  s1->axis_pos = AxisPosition::ORIGIN;
  s1->bind_multicore = false;
  s1->is_last = false;
  s1->is_node_innerest_dim = false;
  s1->size = sym_s1;

  AttAxisPtr s2 = std::make_shared<AttAxis>();
  s2->name = "s2";
  s2->axis_pos = AxisPosition::ORIGIN;
  s2->bind_multicore = false;
  s2->is_last = false;
  s2->is_node_innerest_dim = false;
  s2->size = sym_s2;

  AttAxisPtr s2t = std::make_shared<AttAxis>();
  s2t->name = "s2t";
  s2t->axis_pos = AxisPosition::INNER;
  s2t->bind_multicore = false;
  s2t->is_last = false;
  s2t->is_node_innerest_dim = false;
  s2t->size = sym_s2t;
  s2t->orig_axis.push_back(s2.get());
  s2t->from_axis = {s2.get()};

  AttAxisPtr s1s2Tb = std::make_shared<AttAxis>();
  s1s2Tb->name = "s1s2Tb";
  s1s2Tb->axis_pos = AxisPosition::INNER;
  s1s2Tb->bind_multicore = false;
  s1s2Tb->is_last = false;
  s1s2Tb->is_node_innerest_dim = true;
  s1s2Tb->size = sym_s1s2Tb;
  s1s2Tb->orig_axis.push_back(s1.get());
  s1s2Tb->orig_axis.push_back(s2.get());
  s1s2Tb->from_axis = {s1.get()};

  model_info.arg_list.emplace_back(s1);
  model_info.arg_list.emplace_back(s2);
  model_info.arg_list.emplace_back(s2t);
  model_info.arg_list.emplace_back(s1s2Tb);

  Expr core_num = ge::sym::Ceiling((expr_s1 * ge::sym::Ceiling(expr_s2 / expr_s2t)) / expr_s1s2Tb);
  std::map<HardwareDef, Expr> hardware_cons;
  model_info.hardware_cons[HardwareDef::UB] = expr_s1 * CreateExpr(10);
  model_info.hardware_cons[HardwareDef::CORENUM] = core_num;

  model_info.output_size = 1;
  model_info.tiling_case_id = 0;
  return model_info;
}
}  // namespace att
